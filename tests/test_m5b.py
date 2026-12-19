import numpy as np
import pytest
import torch

from splendor_zero import _engine
from splendor_zero.arena.agents import External, Baseline, paired_agents
from splendor_zero.arena.external_l3 import Cestpasphoto, catalog_mapping, encode_cest, M1_TAKES, CEST_TAKES
from splendor_zero.data import CARDS
from splendor_zero.engine import GameBatch
from splendor_zero.inference import SplendorAgent
from splendor_zero.nn import ModelConfig, SetAttention
from splendor_zero.nn.onnx_runtime import export_onnx, OnnxRuntime, check_parity, parity_positions


@pytest.mark.parametrize("arch", [1, 2, 3, 4])
def test_onnx_dynamic_batch_parity(tmp_path, arch):
    torch.manual_seed(17)
    model = SetAttention(ModelConfig(32, 1, 4, arch)).eval()
    path = export_onnx(model, tmp_path / f"v{arch}.onnx")
    runtime = OnnxRuntime(path)
    errors = check_parity(model, runtime, parity_positions())
    assert errors["logits"] < 1e-4 and errors["value"] < 1e-4
    obs, mask = GameBatch(2, [7]).observations()
    agent = SplendorAgent.from_onnx(path, seconds=0.2, safety=0.01, trees=2, sims_per_tree=3)
    agent.warmup(obs[0], mask[0])
    assert mask[0, agent.choose(obs[0], mask[0])]
    print(f"ONNX v{arch} parity: {errors}")


def test_checkpoint_agent_and_partial_search(tmp_path):
    model = SetAttention(ModelConfig(32, 1, 4, 1))
    path = tmp_path / "legacy.pt"
    torch.save(dict(config=dict(d_model=32, layers=1, heads=4), model=model.state_dict()), path)
    agent = SplendorAgent.from_checkpoint(path, seconds=1.0, trees=2, sims_per_tree=2, early_stop=False)
    obs, mask = GameBatch(2, [42]).observations()
    agent.warmup(obs[0], mask[0])
    action = agent.choose(obs[0], mask[0])
    assert mask[0, action] and agent.last["simulations"] == 4
    search = _engine.observation_search(obs[0].tobytes(), [100, 100], [7, 8])
    assert search.partial_choice() is None
    assert not search.request(0.0)[0]
    request = search.request()
    n = len(request[0])
    logits = np.tile(np.arange(149, dtype=np.float32), (n, 1))
    value = np.tile(np.array([0.5, 0.5, 0, 0], dtype=np.float32), (n, 1))
    search.accept(logits.tobytes(), value.tobytes())
    action, visits = search.partial_choice()
    assert mask[0, action] and visits == 0
    request = search.request()
    search.accept(logits[:len(request[0])].tobytes(), value[:len(request[0])].tobytes())
    action, visits = search.partial_choice()
    assert mask[0, action] and visits > 0
    with pytest.raises(ValueError):
        search.results()
    # A supplied hidden opponent identity must be rejected at the API boundary.
    game = GameBatch(2, [7])
    game.step([27])
    row, _ = game.observations()
    bad = row[0].copy()
    bad[34+103] = 10
    with pytest.raises(ValueError, match="hidden"):
        _engine.observation_mask(bad.tobytes())


def discard_game():
    game = GameBatch(2, [19])
    for _ in range(80):
        obs, mask = game.observations()
        if obs[0, 2] == 1:
            return game
        takes = np.flatnonzero(mask[0, 30:60]) + 30
        action = int(takes[-1]) if len(takes) else int(np.flatnonzero(mask[0])[0])
        game.step([action])
    raise AssertionError("no discard phase")


def test_whole_turn_budget_shared():
    game = GameBatch(2, [19])
    # Reach a main action which overflows the current hand.
    for _ in range(80):
        obs, mask = game.observations()
        actor = int(obs[0, 1])
        takes = np.flatnonzero(mask[0, 30:60]) + 30
        held = int(obs[0, 34+115*actor:40+115*actor].sum())
        if obs[0, 2] == 0 and held >= 9 and len(takes) and takes[-1] >= 45:
            break
        game.step([int(takes[-1]) if len(takes) else int(np.flatnonzero(mask[0])[0])])
    else:
        raise AssertionError("no overflowing main")
    now = [100.]
    calls = []
    def evaluate(rows, masks):
        calls.append(len(rows))
        now[0] += 0.2
        logits = np.zeros((len(rows), 149), dtype=np.float32)
        logits[:, int(takes[-1])] = 10
        values = np.tile(np.array([0.5, 0.5, 0, 0], dtype=np.float32), (len(rows), 1))
        return logits, values
    agent = SplendorAgent(evaluate, seconds=1, safety=0.05, trees=1,
                          sims_per_tree=1, clock=lambda: now[0])
    assert mask[0, agent.choose(obs[0], mask[0])]
    end = agent.deadline
    game.step([int(takes[-1])])
    obs, mask = game.observations()
    assert obs[0, 2] == 1
    now[0] = end - 0.01
    count = len(calls)
    assert mask[0, agent.choose(obs[0], mask[0])]
    assert agent.deadline == end and len(calls) == count
    assert agent.last["simulations"] == 0
    game.step([agent.last["action"]])
    obs, mask = game.observations()
    assert mask[0, agent.choose(obs[0], mask[0])]
    assert agent.deadline > end


def local_catalog():
    return [[[c for c in CARDS if c[0] == tier and c[1] == color]
             for color in range(5)] for tier in (1, 2, 3)]


def test_cest_mapping_unknown_world_and_fallback():
    catalog = local_catalog()
    mapping = catalog_mapping(catalog)
    game = GameBatch(2, [7])
    game.step([27])
    obs, mask = game.observations()
    state, translation = encode_cest(obs[0], mapping, np.random.default_rng(1))
    altered = obs[0].copy()
    altered[34+103] = 10
    sampled, _ = encode_cest(altered, mapping, np.random.default_rng(1))
    np.testing.assert_array_equal(state, sampled)
    assert state.shape == (56, 7)
    for i in range(3):
        assert state[25+2*i, :5].sum() == obs[0, 14+i]
    for old, colors in enumerate(CEST_TAKES, 30):
        assert M1_TAKES[translation[old]-30] == colors
    def worker(state, seed):
        pi = np.zeros(81)
        pi[12] = 1.
        return pi, np.ones(81)
    adapter = Cestpasphoto(worker, catalog, worlds=2)
    assert adapter(obs[0], mask[0], np.random.default_rng(5)) == 15
    cut = discard_game()
    row, legal = cut.observations()
    assert legal[0, adapter(row[0], legal[0], np.random.default_rng(5))]
    assert adapter.report()["fallback_discard"] == 1
    # Mock external opponent through the real Arena bridge.
    report = paired_agents(External(adapter), Baseline(), [42], limit=5, bootstrap=10)
    assert report["unfinished"] == 2
    assert adapter.report()["decisions"] > 2


def test_cest_root_intersection_no_silent_illegal():
    game = GameBatch(2, [7])
    obs, mask = game.observations()
    def illegal(state, seed):
        pi = np.zeros(81)
        pi[60] = 1  # upstream voluntary give, no canonical main counterpart
        return pi, np.ones(81)
    adapter = Cestpasphoto(illegal, local_catalog(), worlds=1)
    action = adapter(obs[0], mask[0], np.random.default_rng(42))
    assert mask[0, action]
    assert adapter.report()["fallback_no_common_search_mass"] == 1
