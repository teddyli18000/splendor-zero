from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
import pytest
import torch

from splendor_zero.engine import GameBatch
from splendor_zero.search import SearchConfig, evaluate_double_buffer, evaluate_search
from splendor_zero.train import fresh_value_ce, smooth_value, train_step
from splendor_zero.train.checkpoints import Checkpoints
from splendor_zero.train.replay import Replay
from splendor_zero.train.schedule import lr_scheduler, restore_scheduler
from splendor_zero.train.selfplay import selfplay


class FixedNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.owner = threading.get_ident()

    def forward(self, obs, mask):
        assert threading.get_ident() == self.owner
        action = torch.arange(149, device=obs.device).float()
        logits = (-action / 100).expand(len(obs), -1).masked_fill(~mask.bool(), -1e9)
        values = torch.tensor([0.75, 0.25, 0., 0.], device=obs.device).expand(len(obs), -1)
        return logits, values, None, None


def test_value_smoothing_active_seats_only():
    targets = torch.tensor([[1., 0., 0., 0.], [0., 0.5, 0.5, 0.], [0., 0., 0., 1.]])
    n = torch.tensor([2., 3., 4.])
    expected = torch.tensor([[0.975, 0.025, 0., 0.],
                             [0.05/3, 0.475+0.05/3, 0.475+0.05/3, 0.],
                             [0.0125, 0.0125, 0.0125, 0.9625]])
    torch.testing.assert_close(smooth_value(targets, n, 0.05), expected)
    torch.testing.assert_close(smooth_value(targets, n, 0), targets)
    torch.testing.assert_close(smooth_value(targets, n, 0.05).sum(-1), torch.ones(3))


def test_weighted_training_loss_and_hard_ce():
    from splendor_zero.nn import ModelConfig, SetAttention
    model = SetAttention(ModelConfig(32, 1, 4))
    replay = Replay(1)
    obs, mask = GameBatch(2, [42]).observations()
    policy = mask[0].astype(np.float32)
    policy /= policy.sum()
    replay.append(obs[0], mask[0], policy, [1, 0, 0, 0], 5, 2, True)
    device = torch.device("cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0)
    with torch.no_grad():
        logits, values, _, _ = model(torch.tensor(obs), torch.tensor(mask))
        expected_hard = -values[0, 0].log().item()
        expected_smooth = -(torch.tensor([0.975, 0.025]) * values[0, :2].log()).sum().item()
    metrics = train_step(model, optimizer, replay, np.random.default_rng(42), device, 1,
                         aux_weight=0, value_weight=0.25, value_smoothing=0.05)
    assert metrics["value"] == pytest.approx(expected_hard, abs=1e-6)
    assert metrics["loss"] == pytest.approx(metrics["policy"] + 0.25 * expected_smooth, abs=1e-6)
    assert metrics["policy_kl"] >= -1e-6


def test_recent_replay_ce_wraparound():
    replay = Replay(4)
    obs, mask = GameBatch(2, [42]).observations()
    for i in range(7):
        value = [1, 0, 0, 0] if i < 5 else [0, 1, 0, 0]
        replay.append(obs[0], mask[0], None, value, i, 0, False)
    rng = np.random.default_rng(4)
    assert set(replay.sample_recent(256, 2, rng)["turns_remaining"]) == {5, 6}
    assert set(replay.sample_recent(256, 7, rng)["turns_remaining"]) == {3, 4, 5, 6}
    model = FixedNetwork()
    assert fresh_value_ce(model, replay, 2, rng, torch.device("cpu")) == pytest.approx(-np.log(0.25))
    assert fresh_value_ce(model, replay, 0, rng, torch.device("cpu")) is None


def test_scheduler_recovers_old_zero_lr():
    p = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([p], lr=0.001)
    old = lr_scheduler(opt, 1, 2, min_lr_ratio=0)
    for _ in range(5):
        opt.step()
        old.step()
    assert opt.param_groups[0]["lr"] == 0
    new_opt = torch.optim.AdamW([p], lr=0.001)
    new = lr_scheduler(new_opt, 1, 2, min_lr_ratio=0.1)
    new_opt.load_state_dict(opt.state_dict())
    restore_scheduler(new, old.state_dict())
    assert new.get_last_lr()[0] == pytest.approx(0.0001)
    assert new_opt.param_groups[0]["lr"] == pytest.approx(0.0001)
    new_opt.step()
    new.step()
    assert new_opt.param_groups[0]["lr"] == pytest.approx(0.0001)


@pytest.mark.parametrize("budgets", [[1, 2, 17], [17, 8, 1], [3, 4, 5]])
def test_double_buffer_matches_native_search(budgets):
    batch = GameBatch(2, [12, 13, 14])
    cfg = SearchConfig(c_scale=0.3)
    model, device = FixedNetwork(), torch.device("cpu")
    def search(indices):
        return batch._native.search(indices, [budgets[i] for i in indices],
                                    [100+i for i in indices], "gumbel",
                                    cfg.native([8 for _ in indices]))
    full = search([0, 1, 2])
    expected = evaluate_search(full, model, device)
    a, b = search([0, 1]), search([2])
    with ThreadPoolExecutor(max_workers=1) as executor:
        actual = evaluate_double_buffer(a, b, model, device, executor)
    np.testing.assert_array_equal(actual[0], expected[0])
    np.testing.assert_array_equal(actual[1], expected[1])
    np.testing.assert_array_equal(a.policy_metrics() + b.policy_metrics(), full.policy_metrics())


def test_double_buffer_preserves_replay_and_rng():
    model, device = FixedNetwork(), torch.device("cpu")
    a, b = Replay(2048), Replay(2048)
    rng1, rng2 = np.random.default_rng(42), np.random.default_rng(42)
    kwargs = dict(games=3, fast=2, full=4, full_prob=0.5, limit=200)
    stats1 = selfplay(model, a, rng1, device, double_buffer=False, **kwargs)
    stats2 = selfplay(model, b, rng2, device, double_buffer=True, **kwargs)
    for key in ('completed', 'truncated', 'samples', 'full_samples', 'decisions',
                'mean_player_turns', 'policy_entropy', 'kl_target_prior', 'eval_rows'):
        assert stats1[key] == stats2[key]
    assert a.size > 0
    assert rng1.bit_generator.state == rng2.bit_generator.state
    np.testing.assert_array_equal(a.data[:a.size], b.data[:b.size])


def test_checkpoint_prune_best_tie_and_resume(tmp_path):
    def report(score, unfinished=0):
        return dict(score_rate=score, unfinished=unfinished)
    (tmp_path / "iteration-other.pt").touch()
    manager = Checkpoints(tmp_path, 3)
    for i, score in enumerate([0.8, 0.6, 0.8, 0.7], 1):
        manager.save(dict(iteration=i, marker=i), report(score))
    assert not (tmp_path / "iteration-000001.pt").exists()
    assert (tmp_path / "iteration-other.pt").exists()
    best = torch.load(tmp_path / "best.pt", weights_only=False)
    assert best["iteration"] == 1 and best["best_arena"]["score_rate"] == 0.8
    manager = Checkpoints(tmp_path, 3)
    manager.save(dict(iteration=5), report(1.0, unfinished=1))
    manager.save(dict(iteration=6), report(0.75))
    assert torch.load(tmp_path / "best.pt", weights_only=False)["iteration"] == 1
    manager.save(dict(iteration=7), report(0.9))
    assert torch.load(tmp_path / "best.pt", weights_only=False)["iteration"] == 7
    assert sorted(p.name for p in tmp_path.glob("iteration-000*.pt")) == [
        "iteration-000005.pt", "iteration-000006.pt", "iteration-000007.pt"]
