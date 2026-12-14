import numpy as np
import pytest
import torch

from splendor_zero.engine import GameBatch
from splendor_zero.nn import ModelConfig, SetAttention, relative_players
from splendor_zero.search import evaluate_search
from splendor_zero.train.replay import Replay, SAMPLE_DTYPE
from splendor_zero.train import train_step


@pytest.mark.parametrize("players", [2, 3, 4])
@pytest.mark.parametrize("arch", [1, 2, 3, 4])
def test_network_shapes_masks_and_relative_seats(players, arch):
    batch = GameBatch(players, [12, 14])
    obs, mask = batch.observations()
    obs, mask = torch.tensor(obs), torch.tensor(mask)
    model = SetAttention(ModelConfig(32, 1, 4, arch)).eval()
    with torch.no_grad():
        logits, value, turns, margin = model(obs, mask)
        assert logits.shape == (2, 149)
        assert value.shape == (2, 4)
        assert turns.shape == margin.shape == (2,)
        assert torch.all(logits[~mask.bool()] == -1e9)
        torch.testing.assert_close(value.sum(-1), torch.ones(2))
        assert torch.all(value[:, players:] == 0)
        # Rotate absolute seats and actor together: same relative view.
        rotated = obs.clone()
        rotated[:, 1] = 1
        rotated[:, 34:34+115*players] = obs[:, 34:34+115*players].reshape(2, players, 115).roll(1, dims=1).reshape(2, -1)
        torch.testing.assert_close(relative_players(obs)[0][:, :players], relative_players(rotated)[0][:, :players])
        torch.testing.assert_close(model(rotated, mask)[0], logits)
        # Board slot swap => matching buy/reserve logits swap.
        swapped = obs.clone()
        swapped[:, [22, 23]] = obs[:, [23, 22]]
        swapped_mask = mask.clone()
        swapped_mask[:, [0, 1, 15, 16]] = mask[:, [1, 0, 16, 15]]
        expected = logits.clone()
        expected[:, [0, 1, 15, 16]] = logits[:, [1, 0, 16, 15]]
        torch.testing.assert_close(model(swapped, swapped_mask)[0], expected, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("arch", [1, 2, 3, 4])
def test_hidden_reserve_is_not_an_input(arch):
    game = GameBatch(2, [7])
    game.step([27])
    obs, mask = game.observations()
    obs, mask = torch.tensor(obs), torch.tensor(mask)
    altered = obs.clone()
    altered[:, 34+103] = 10
    model = SetAttention(ModelConfig(32, 1, 4, arch)).eval()
    with torch.no_grad():
        for expected, actual in zip(model(obs, mask), model(altered, mask)):
            torch.testing.assert_close(actual, expected)


def test_batch_search_and_replay_training():
    torch.set_num_threads(1)
    device = torch.device("cpu")
    model = SetAttention(ModelConfig(32, 1, 4))
    game = GameBatch(2, [12, 13])
    obs, mask = game.observations()
    search = game._native.search([0, 1], [3, 7], [4, 5], "gumbel")
    actions, policies = evaluate_search(search, model, device)
    assert actions.shape == (2,) and policies.shape == (2, 149)
    np.testing.assert_allclose(policies.sum(1), 1, atol=1e-5)
    assert np.all(policies[mask == 0] == 0)
    assert np.all(mask[np.arange(2), actions] == 1)
    replay = Replay(2)
    assert replay.nbytes == 2 * SAMPLE_DTYPE.itemsize
    assert 1_000_000 * SAMPLE_DTYPE.itemsize < 1_000_000_000
    for i in range(3):
        replay.append(obs[0], mask[0], policies[0], [1, 0, 0, 0], i+1, 3, i % 2 == 0)
    assert replay.size == 2 and replay.cursor == 1
    assert replay.data[0]["turns_remaining"] == 3
    assert not replay.data[1]["has_policy"]
    assert np.all(replay.data[1]["policy"] == 0)
    optimizer = torch.optim.AdamW(model.parameters())
    before = model.value.weight.detach().clone()
    metrics = train_step(model, optimizer, replay, np.random.default_rng(2), device, 4)
    assert all(np.isfinite(v) for v in metrics.values())
    assert not torch.equal(before, model.value.weight)
