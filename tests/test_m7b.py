"""M7B inference integration: Mode::Bifv deploy/Arena, candidate cap, deadline, DAG telemetry & CLI."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from splendor_zero import _engine
from splendor_zero.arena.agents import Baseline, Neural, paired_agents
from splendor_zero.arena.analytics import enrich
from splendor_zero.engine import ACTION_COUNT, OBS_SIZE, GameBatch
from splendor_zero.inference import SplendorAgent
from splendor_zero.nn import ModelConfig, SetAttention
from splendor_zero.search import SearchConfig

ROOT = Path(__file__).resolve().parents[1]
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="2")


def fixed(obs, mask):
    offset = obs.astype(np.uint32).sum(1)
    p = ((offset[:, None] + np.arange(ACTION_COUNT)[None, :] * 7) % 47).astype(np.float32) / 20
    v = (offset % 71).astype(np.float32) / 100
    return p, np.stack((v, 1 - v, v * 0, v * 0), -1)


def _eval_batch(search):
    while True:
        ids, rows, masks = search.request()
        if not ids:
            break
        p, v = fixed(
            np.frombuffer(rows, np.uint8).reshape(-1, OBS_SIZE),
            np.frombuffer(masks, np.uint8).reshape(-1, ACTION_COUNT),
        )
        search.accept(p.astype("<f4").tobytes(), v.astype("<f4").tobytes())


def test_bifv_search_and_dag_telemetry():
    obs, mask = GameBatch(2, [7]).observations()
    row = obs[0].tobytes()

    search = _engine.observation_search(row, [16, 16], [7, 8], True, None, "bifv")
    _eval_batch(search)
    actions, policies = search.results()
    policy = np.frombuffer(policies, dtype="<f4").reshape(2, ACTION_COUNT)
    for idx in (0, 1):
        assert mask[0, actions[idx]]
        np.testing.assert_allclose(policy[idx].sum(), 1.0, atol=1e-5)
        assert np.all(policy[idx, mask[0] == 0] == 0)
    hits, lookups = search.dag_stats()
    assert lookups > 0 and 0 <= hits <= lookups

    wave = _engine.observation_wave_search(row, 32, 7, True, SearchConfig(gumbel_scale=0).native([16]), 8)
    _eval_batch(wave)
    whits, wlookups = wave.dag_stats()
    assert wlookups > 0 and 0 <= whits <= wlookups


def test_candidate_cap_configuration():
    with pytest.raises(ValueError):
        SearchConfig(candidate_cap=0)
    with pytest.raises(ValueError):
        SplendorAgent(fixed, candidate_cap=0)

    assert SearchConfig().candidates_for("gumbel") == [16]
    assert SearchConfig().candidates_for("bifv") == [ACTION_COUNT]
    assert SearchConfig(candidate_cap=24).candidates_for("gumbel") == [24]
    assert SearchConfig(candidate_cap=12).candidates_for("bifv") == [12]

    obs, mask = GameBatch(2, [7]).observations()
    row = obs[0].tobytes()

    # Gumbel accepts configurable candidate caps above 16 and below 16.
    for cap, budget in ((4, 16), (24, 48)):
        cfg = SearchConfig(gumbel_scale=0.0, candidate_cap=cap)
        wave = _engine.observation_wave_search(row, budget, 7, True, cfg.native(cfg.candidates_for("gumbel")), cap)
        _eval_batch(wave)
        choice, visits = wave.partial_choice()
        assert mask[0, choice] and visits == budget

    # BIFV accepts explicit candidate cap as well as unlimited (None).
    for cap in (None, 4):
        agent = SplendorAgent(
            fixed, seconds=5.0, trees=2, sims_per_tree=12,
            search="bifv", crn=True, endgame=False, candidate_cap=cap,
        )
        action = agent.choose(obs[0], mask[0])
        assert mask[0, action]
        assert agent.last["simulations"] == 24
        assert agent.last["dag_lookups"] > 0


def test_bifv_deploy_deadline_and_reset():
    obs, mask = GameBatch(2, [7]).observations()
    now = [100.0]

    def timed_eval(rows, masks):
        now[0] += 0.25
        return fixed(rows, masks)

    agent = SplendorAgent(
        timed_eval, seconds=1.0, safety=0.05, trees=2, sims_per_tree=16,
        clock=lambda: now[0], crn=True, endgame=False, search="bifv",
    )
    action = agent.choose(obs[0], mask[0])
    assert mask[0, action]
    assert 0 < agent.last["simulations"] < 32
    assert not agent.last["overrun"]
    assert agent.last["dag_lookups"] > 0
    assert agent.dag_lookups == agent.last["dag_lookups"]
    assert agent.dag_hits == agent.last["dag_hits"]
    assert 0.0 <= agent.last["dag_hit_rate"] <= 1.0

    # Expired whole-turn deadline triggers zero evaluations and legal fallback.
    misses = agent.cache_misses
    prev_lookups = agent.dag_lookups
    fallback = agent.choose(obs[0], mask[0], deadline=now[0] - 1.0)
    assert mask[0, fallback]
    assert agent.cache_misses == misses
    assert agent.last["reason"] == "fallback"
    assert agent.last["dag_lookups"] == 0 and agent.dag_lookups == prev_lookups

    agent.reset()
    assert agent.dag_hits == 0 and agent.dag_lookups == 0


def test_neural_bifv_and_arena_telemetry():
    model = SetAttention(ModelConfig(32, 1, 4, 3)).eval()
    agent = Neural(
        model, torch.device("cpu"), sims=8, mode="bifv",
        config=SearchConfig(gumbel_scale=0.0, crn=True, candidate_cap=8),
    )
    report = paired_agents(agent, Baseline(), [42], limit=6, bootstrap=10, telemetry=True)
    enrich(report)
    assert len(report["games"]) == 2
    for g in report["games"]:
        seat = g["a_seat"]
        assert g["dag_stats"][seat]["lookups"] > 0
        assert g["dag_stats"][1 - seat] is None
    assert report["dag_telemetry"]["A"]["lookups"] > 0
    assert 0.0 <= report["dag_telemetry"]["A"]["hit_rate"] <= 1.0
    assert report["dag_telemetry"]["B"] is None


def test_arena_cli_bifv_candidate_cap_and_endgame_solver(tmp_path):
    path = tmp_path / "tiny.pt"
    model = SetAttention(ModelConfig(32, 1, 4, 3))
    torch.save(dict(config=vars(model.config), model=model.state_dict()), path)
    out = tmp_path / "arena_bifv.json"
    summary = tmp_path / "summary.md"
    cmd = [
        sys.executable, str(ROOT / "scripts/arena_match.py"),
        "--agent-a", "deploy", "--checkpoint-a", str(path), "--search-a", "bifv",
        "--candidate-cap-a", "8", "--endgame-solver-a",
        "--seconds-a", "0.5", "--sims-a", "4", "--trees-a", "2",
        "--agent-b", "neural", "--checkpoint-b", str(path), "--search-b", "bifv",
        "--no-endgame-solver-b", "--sims-b", "4",
        "--pairs", "1", "--limit", "6", "--output", str(out), "--summary-md", str(summary),
    ]
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=60, env=ENV)
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(out.read_text())
    assert data["status"] == "complete" and data["pairs"] == 1
    assert data["agent_a"]["search"] == "bifv"
    assert data["agent_a"]["candidate_cap"] == 8
    assert data["agent_a"]["endgame_cert"] is True
    assert data["agent_a"]["sims_kind"] == "per-tree maximum"
    assert data["agent_b"]["search"] == "bifv"
    assert data["agent_b"]["candidate_cap"] is None
    assert data["agent_b"]["endgame_cert"] is False
    assert data["dag_telemetry"]["A"]["lookups"] > 0
    assert data["dag_telemetry"]["B"]["lookups"] > 0
    assert "DAG hit rate" in summary.read_text()

    # Invalid CLI combinations should be rejected cleanly.
    bad_cap = subprocess.run(
        [sys.executable, str(ROOT / "scripts/arena_match.py"),
         "--agent-a", "deploy", "--checkpoint-a", str(path), "--search-a", "puct",
         "--candidate-cap-a", "8", "--agent-b", "l1", "--pairs", "1"],
        text=True, capture_output=True, timeout=30, env=ENV,
    )
    assert bad_cap.returncode != 0
