import numpy as np
import torch

from splendor_zero.arena.agents import Baseline, Neural, paired_agents, paired_agents_batched
from splendor_zero.engine import GameBatch
from splendor_zero.search import SearchConfig, evaluate_search
from splendor_zero.train.schedule import ReplayBudget, lr_scheduler


def test_replay_ratio_warmup_and_remainder():
    budget = ReplayBudget(2.0, 8)
    assert budget.updates(4, 400, 128) == 0
    assert budget.credit == 0
    assert budget.updates(4, 100, 128) == 1
    assert budget.credit == 72
    assert budget.updates(0, 0, 128) == 0
    assert budget.updates(4, 100, 128) == 2
    assert budget.credit == 16


def test_scheduler_roundtrip():
    p = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.AdamW([p], lr=0.01)
    sched = lr_scheduler(opt, 2, 10)
    for _ in range(5):
        opt.step()
        sched.step()
    restored = torch.optim.AdamW([p], lr=0.01)
    resumed = lr_scheduler(restored, 2, 10)
    restored.load_state_dict(opt.state_dict())
    resumed.load_state_dict(sched.state_dict())
    for _ in range(3):
        opt.step()
        sched.step()
        restored.step()
        resumed.step()
        assert restored.param_groups[0]["lr"] == opt.param_groups[0]["lr"]


class FixedNetwork(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.max_batch = 0

    def forward(self, obs, mask):
        self.max_batch = max(self.max_batch, len(obs))
        # Row-independent deterministic scores, encourage buys, avoid ties.
        action = torch.arange(149, device=obs.device).float()
        logits = (-action / 100).expand(len(obs), -1).masked_fill(~mask.bool(), -1e9)
        values = torch.tensor([0.5, 0.5, 0., 0.], device=obs.device).expand(len(obs), -1)
        return logits, values, None, None


def test_search_parameters_and_prior_kl():
    game = GameBatch(2, [42, 43])
    cfg = SearchConfig(c_scale=1.0, q_norm="minmax", gumbel_scale=0.0)
    search = game._native.search([0, 1], [17, 3], [7, 8], "gumbel", cfg.native([16, 2]))
    actions, targets = evaluate_search(search, FixedNetwork(), torch.device("cpu"))
    _, masks = game.observations()
    assert np.all(masks[np.arange(2), actions])
    np.testing.assert_allclose(targets.sum(1), 1, atol=1e-6)
    metrics = np.asarray(search.policy_metrics())
    assert metrics.shape == (2, 2) and np.isfinite(metrics).all()
    assert (metrics >= 0).all()


def test_batched_arena_matches_serial():
    model = FixedNetwork()
    agent = Neural(model, torch.device("cpu"), sims=2)
    assert agent.config.gumbel_scale == 0
    # Small cap exercises unfinished games and frozen result snapshots.
    for limit in (3, 400):
        serial = paired_agents(agent, Baseline(), [12, 34], limit=limit, bootstrap=50)
        batched = paired_agents_batched(agent, Baseline(), [12, 34], limit=limit, bootstrap=50)
        for key in ("wins", "draws", "losses", "unfinished", "score_rate", "ci95", "pairs",
                    "first_player_win_rate", "a_seat_0_win_rate", "a_seat_1_win_rate"):
            assert serial[key] == batched[key]
        for x, y in zip(serial["games"], batched["games"]):
            for key in ("seed", "a_seat", "agent_seeds", "outcome", "scores", "turns", "turn_counts"):
                assert x[key] == y[key]
        assert batched["wall_seconds"] > 0
    assert model.max_batch > 1
