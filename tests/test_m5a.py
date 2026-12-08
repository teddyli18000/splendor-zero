import numpy as np
import pytest
import torch

from splendor_zero.data import CARDS
from splendor_zero.engine import GameBatch, ACTION_COUNT, OBS_SIZE
from splendor_zero.nn import ModelConfig, SetAttention, card_shortfalls, deck_features, relative_players
from splendor_zero.search import LeafEvaluator
from splendor_zero.train.replay import Replay, POOL_DTYPE, SAMPLE_DTYPE
from splendor_zero.train.selfplay import selfplay


def test_gold_is_shared_across_colors():
    cost = torch.tensor([3, 2, 0, 0, 0])
    blocks = torch.zeros((3, 115), dtype=torch.uint8)
    blocks[:, 0] = 1
    blocks[:, 6] = 1
    blocks[:, 1] = 1
    blocks[:, 5] = torch.tensor([0, 1, 2], dtype=torch.uint8)
    features, total = card_shortfalls(cost, blocks)
    torch.testing.assert_close(total, torch.tensor([2, 1, 0]))
    torch.testing.assert_close(features[:, :5], torch.tensor([[1., 1., 0., 0., 0.]]).expand(3, -1) / 7)
    torch.testing.assert_close(features[:, -1], torch.tensor([0., 0., 1.]))


@pytest.mark.parametrize("players", [2, 3, 4])
def test_board_affordability_matches_engine(players):
    model = SetAttention(ModelConfig(32, 1, 4, 2))
    game = GameBatch(players, [42])
    for step in range(20):
        obs, mask = game.observations()
        row = torch.tensor(obs)
        blocks, live = relative_players(row)
        if row[0, 2] == 0:
            ids = row[:, 22:34].long()
            _, total = card_shortfalls(model.costs[ids][:, :, None, :], blocks[:, None, :, :])
            expected = ((total[:, :, 0] == 0) & (ids != 255)).numpy()
            np.testing.assert_array_equal(expected, mask[:, :12].astype(bool))
        if not mask.any():
            break
        game.step([game._native.baseline(0, step, 0)])


def test_unknown_deck_counts_and_hidden_id():
    model = SetAttention(ModelConfig(32, 1, 4, 2)).eval()
    game = GameBatch(2, [7])
    game.step([27])
    obs, mask = game.observations()
    row = torch.tensor(obs)
    blocks, live = relative_players(row)
    reserves = blocks[:, :, 103:112].reshape(1, 4, 3, 3)
    ids, tier, hidden = reserves.unbind(-1)
    visible = (ids != 255) & ((hidden == 0) | (torch.arange(4)[None, :, None] == 0))
    ids = torch.where(visible & live[:, :, None] & (tier != 0), ids, 255)
    actual = deck_features(row, blocks, live, ids, model.deck_groups).reshape(3, 6)
    known = set(int(i) for i in row[0, 22:34] if i != 255)
    known.update(int(i) for i in ids.flatten() if i != 255)
    for p in blocks[0, :2]:
        known.update(i for i, x in enumerate(p[13:103]) if x)
    expected = []
    for t in range(1, 4):
        cards = [c for i, c in enumerate(CARDS) if c[0] == t and i not in known]
        assert len(cards) == int(row[0, 13+t]) + int(t == 1)
        expected.append([sum(c[1] == k for c in cards)/len(cards) for k in range(5)]
                        + [sum(c[2] >= 3 for c in cards)/len(cards)])
    torch.testing.assert_close(actual, torch.tensor(expected))
    empty = row.clone()
    empty[:, 14] = 0
    assert not deck_features(empty, blocks, live, ids, model.deck_groups)[0, :6].any()
    altered = row.clone()
    altered[:, 34+103] = 10
    with torch.inference_mode():
        for a, b in zip(model(row, torch.tensor(mask)), model(altered, torch.tensor(mask))):
            torch.testing.assert_close(a, b)


def test_v1_checkpoint_config_and_v2_gradient(tmp_path):
    legacy = SetAttention(ModelConfig(32, 1, 4, 1)).eval()
    path = tmp_path / "legacy.pt"
    torch.save(dict(config=dict(d_model=32, layers=1, heads=4), model=legacy.state_dict()), path)
    ckpt = torch.load(path, weights_only=True)
    restored = SetAttention(ModelConfig.from_checkpoint(ckpt["config"])).eval()
    restored.load_state_dict(ckpt["model"], strict=True)
    assert restored.config.arch_version == 1
    assert restored.card_encoder[0].in_features == 19
    assert restored.noble_encoder[0].in_features == 6
    assert restored.global_encoder[0].in_features == 16
    obs, mask = map(torch.tensor, GameBatch(4, [7, 8]).observations())
    with torch.no_grad():
        for a, b in zip(legacy(obs, mask), restored(obs, mask)):
            torch.testing.assert_close(a, b)
    model = SetAttention(ModelConfig(32, 1, 4, 2))
    logits, value, tempo, margin = model(obs, mask)
    loss = -value[:, 0].log().mean() - logits.log_softmax(-1)[mask.bool()].mean() + tempo.mean() + margin.mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


class FixedNetwork(torch.nn.Module):
    def forward(self, obs, mask):
        assert (obs[:, 0] >= 2).all() and mask.any(-1).all()
        action = torch.arange(ACTION_COUNT, device=obs.device).float()
        logits = (-action / 100).expand(len(obs), -1).masked_fill(~mask.bool(), -1e9)
        value = torch.tensor([0.5, 0.5, 0., 0.], device=obs.device).expand(len(obs), -1)
        return logits, value, None, None


def test_static_padding_and_staging_reuse():
    model = FixedNetwork()
    device = torch.device("cpu")
    game = GameBatch(2, [7, 8])
    rows, masks = game._native.observations()
    request = ([0, 1], rows, masks)
    eager = LeafEvaluator(model, device, False, 4)
    fixed = LeafEvaluator(model, device, False, 4, static=True)
    assert eager(request) == fixed(request)
    assert eager(([0], rows[:OBS_SIZE], masks[:ACTION_COUNT])) == fixed(([0], rows[:OBS_SIZE], masks[:ACTION_COUNT]))
    assert fixed.eval_rows == 3 and fixed.padded_rows == 5
    assert fixed.requests == 2


def test_packed_replay_ring():
    rows = np.zeros(7, dtype=POOL_DTYPE)
    rows["turns_remaining"] = np.arange(7)
    rows["has_policy"] = True
    rows["policy"][:, 0] = 0.123456
    replay = Replay(4)
    assert replay.append_packed(rows[:2].tobytes()) == 2
    assert replay.append_packed(rows.tobytes()) == 7
    assert replay.size == 4 and replay.cursor == 1
    assert set(replay.data["turns_remaining"]) == {3, 4, 5, 6}
    assert replay.data["policy"][0, 0] == np.float16(0.123456)
    assert SAMPLE_DTYPE.itemsize == 966


def test_pool_replay_and_metrics():
    model = FixedNetwork()
    replay = Replay(4096)
    stats = selfplay(model, replay, np.random.default_rng(7), torch.device("cpu"),
                     games=5, pool_slots=3, fast=2, full=4, full_prob=0.5, limit=200)
    assert stats["completed"] + stats["truncated"] == 5
    assert stats["completed"] > 0 and stats["samples"] == replay.size
    assert stats["eval_rows"] >= stats["decisions"]
    assert 1 <= stats["mean_leaf_batch"] <= 3
    assert stats["mean_player_turns"] > 0
    rows = replay.data[:replay.size]
    np.testing.assert_allclose(rows["value"].sum(-1), 1)
    assert not rows["policy"][~rows["has_policy"]].any()
    assert not rows["policy"][rows["mask"] == 0].any()
    np.testing.assert_allclose(rows["policy"][rows["has_policy"]].astype(np.float32).sum(-1), 1, atol=5e-4)
    empty = Replay(32)
    cut = selfplay(model, empty, np.random.default_rng(7), torch.device("cpu"),
                   games=5, pool_slots=3, fast=2, full=4, limit=1)
    assert cut["truncated"] == 5 and cut["completed"] == empty.size == 0
    assert cut["mean_player_turns"] is None
