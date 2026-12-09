import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from splendor_zero.arena.plugin import Plugin, PluginError
from splendor_zero.arena.analytics import sign_permutation, enrich
from splendor_zero.engine import GameBatch
from splendor_zero.nn import ModelConfig, SetAttention

ROOT = Path(__file__).resolve().parents[1]
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", RAYON_NUM_THREADS="2")


@pytest.fixture
def mock_plugin(tmp_path):
    path = tmp_path / "mock.py"
    path.write_text("""
import base64
import json
import sys
import time
from pathlib import Path
mode = sys.argv[1] if len(sys.argv) > 1 else "legal"
for line in sys.stdin:
    m = json.loads(line)
    op = m["op"]
    if op == "init":
        assert (m["protocol"], m["obs_size"], m["action_count"]) == (1, 494, 149)
        assert len(m["cards"]) == 90 and len(m["nobles"]) == 10
        print(json.dumps(dict(ok=True, name="mock", config={"mode": mode})), flush=True)
    elif op == "game_start":
        assert m["seat"] in (0,1)
        if mode == "interrupt":
            with Path(sys.argv[2]).open("a") as f:
                f.write(json.dumps(m) + "\\n")
            marker = Path(sys.argv[2]+".marker")
            if m["game_index"] == 2 and not marker.exists():
                marker.touch()
                sys.exit(7)
        print(json.dumps(dict(ok=True)), flush=True)
    elif op == "game_end":
        assert len(m["scores"]) == 2
        print(json.dumps(dict(ok=True)), flush=True)
    elif op == "act":
        obs = base64.b64decode(m["obs_b64"])
        mask = base64.b64decode(m["mask_b64"])
        assert len(obs) == 494 and len(mask) == 149
        assert 0 <= m["rng_seed"] < 2**64
        if mode == "timeout":
            time.sleep(10)
        if mode == "exit":
            sys.exit(7)
        if mode == "malformed":
            print("not-json", flush=True)
            continue
        if mode == "illegal":
            action = next(i for i, x in enumerate(mask) if not x)
        elif mode == "bool":
            action = True
        else:
            order = list(range(15)) + list(range(54, 29, -1)) + list(range(55, 60)) + list(range(15, 30)) + list(range(60, 149))
            action = next(i for i in order if mask[i])
        print(json.dumps(dict(action=action, meta={"rng_seed": m["rng_seed"]})), flush=True)
    elif op == "close":
        sys.exit(0)
""")
    return path


def decision():
    obs, mask = GameBatch(2, [42]).observations()
    return SimpleNamespace(obs=obs[0], mask=mask[0])


def test_plugin_handshake_and_close(mock_plugin):
    with Plugin([sys.executable, str(mock_plugin)], timeout=2) as plugin:
        assert plugin.info["name"] == "mock"
        plugin.game_start(0, 7, 0)
        d = decision()
        action = plugin.choose(d, np.random.default_rng(7))
        assert d.mask[action]
        assert plugin.last_meta["rng_seed"] == int(np.random.default_rng(7).integers(0, 2**64, dtype=np.uint64))
        plugin.game_end(dict(outcome=[1.,0.], scores=[15,10]))
    assert plugin.process.poll() == 0 and plugin.closed


@pytest.mark.parametrize("mode", ["illegal", "bool", "malformed", "exit", "timeout"])
def test_plugin_failure_teardown(mock_plugin, mode):
    plugin = Plugin([sys.executable, str(mock_plugin), mode], timeout=2)
    with pytest.raises(PluginError):
        plugin.choose(decision(), np.random.default_rng(7))
    assert plugin.closed and plugin.process.poll() is not None
    plugin.close()


def test_exact_sign_permutation():
    assert sign_permutation([2,2]) == dict(two_sided=.5,a_greater=.25,b_greater=1.)
    assert sign_permutation([2,-2,0]) == dict(two_sided=1.,a_greater=.75,b_greater=.75)
    assert sign_permutation([0,0]) == dict(two_sided=1.,a_greater=1.,b_greater=1.)


@pytest.mark.parametrize("kind", ["l1", "neural"])
def test_paired_cli(tmp_path, mock_plugin, kind):
    report = tmp_path/"report.json"
    summary = tmp_path/"score.md"
    log = tmp_path/"starts.jsonl"
    cmd = [sys.executable, str(ROOT/"scripts/arena_match.py"), "--agent-a", kind,
           "--agent-b", "plugin", "--plugin-arg-b="+sys.executable,
           "--plugin-arg-b="+str(mock_plugin), "--pairs", "2", "--seed", "42",
           "--rng-seed", "7", "--output", str(report), "--summary-md", str(summary)]
    if kind == "neural":
        checkpoint = tmp_path/"tiny.pt"
        torch.manual_seed(7)
        model = SetAttention(ModelConfig(32,1,4,3))
        torch.save(dict(config=vars(model.config), model=model.state_dict()), checkpoint)
        cmd.extend(["--checkpoint-a", str(checkpoint), "--sims-a", "1"])
    else:
        cmd.extend(["--plugin-arg-b=interrupt", "--plugin-arg-b="+str(log), "--warmup-pairs", "1"])
        interrupted = subprocess.run(cmd, text=True, capture_output=True, timeout=60, env=ENV)
        assert interrupted.returncode != 0
        saved = json.loads(report.read_text())
        assert saved["pairs"] == 1 and saved["status"] == "running"
        cmd.append("--resume")
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=60, env=ENV)
    assert result.returncode == 0, result.stdout+result.stderr
    progress = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert [x["pairs"] for x in progress] == ([2] if kind=="l1" else [1,2])
    data = json.loads(report.read_text())
    assert data["status"] == "complete" and data["pairs"] == 2
    assert data["unfinished"] == 0 and len(data["ci95"]) == 2
    assert [(g["seed"],g["a_seat"]) for g in data["games"]] == [(42,0),(42,1),(43,0),(43,1)]
    assert len({s for g in data["games"] for s in g["agent_seeds"]}) == 8
    assert data["agent_a"]["type"] == kind and data["agent_b"]["plugin"]["name"] == "mock"
    assert data["rng_seed"] == 7 and "git_commit" in data
    assert data["mean_player_turns"] > 0 and set(data["seconds_per_turn"]) == {"A","B"}
    assert all(k in data for k in ("first_player_win_rate","a_seat_0_score_rate","a_seat_1_score_rate"))
    assert data["permutation_p"]["two_sided"] > 0 and len(data["elo_ci95"]) == 2
    assert sum(data["pair_score_histogram"].values()) == 2
    for g in data["games"]:
        assert sum(g["turn_counts"]) == g["turns"]
        for seat in (0,1):
            p = g["profile"][seat]
            assert p["t1"]+p["t2"]+p["t3"] == p["buy_board"]+p["buy_reserved"] == g["bought_cards"][seat]
            assert len(g["completed_turn_seconds"][seat]) == g["turn_counts"][seat]
    for side in ("A","B"):
        assert data["latency"][side]["turn"]["p95"] > 0
        assert data["action_profile"][side]["buy_board"] >= 0
    assert "Elo delta" in summary.read_text() and "take_3/game" in result.stdout
    if kind == "neural":
        assert data["agent_a"]["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    else:
        assert data["games"][:2] == saved["games"]
        starts = [json.loads(line) for line in log.read_text().splitlines()]
        assert [m["game_index"] for m in starts] == [-2,-1,0,1,2,-2,-1,2,3]
        for i,g in enumerate(data["games"]):
            m = [m for m in starts if m["game_index"]==i][-1]
            assert m["seed"] == g["agent_seeds"][1-g["a_seat"]] != g["seed"]
        assert data["warmup_pairs"] == 1


def test_arkenstone_worker_with_stub(tmp_path):
    repo = tmp_path/"stub"
    for name in ("engine","agents","search","eval"):
        (repo/name).mkdir(parents=True)
        (repo/name/"__init__.py").touch()
    (repo/"engine/catalog.py").write_text("""
from dataclasses import dataclass
COLORS = ("black", "red", "green", "blue", "white")
@dataclass
class Card:
    id: int
    level: int
    points: int
    color: int
    cost: tuple
@dataclass
class Noble:
    id: int
    points: int
    requirements: tuple
@dataclass
class Catalog:
    cards: tuple
    nobles: tuple
""")
    (repo/"agents/neural.py").write_text("""
class NeuralAgent:
    @classmethod
    def from_checkpoint(cls, path, *, device, amp):
        assert path.read_bytes() == b"fake"
        assert device == "cpu" and amp
        return cls()
    def decide(self, obs, mask):
        return 99
    def select_action(self, obs, mask):
        return next(mask.actions())
""")
    (repo/"search/gumbel.py").write_text("""
from types import SimpleNamespace
class SearchConfig:
    def __init__(self, **kwargs):
        expected = dict(simulations=13, determinization_pool=4, c_scale=0.3,
                        c_visit=17.0, candidates=6, auto_candidates=True,
                        q_norm="minmax", gumbel_scale=0.2,
                        progressive_widening=True, endgame_solver=True)
        assert kwargs == expected, kwargs
def gumbel_search(obs, mask, root, agent, rng, config):
    assert root == 99
    return SimpleNamespace(action=next(mask.actions()))
""")
    (repo/"agents/hybrid.py").write_text("""
from search.gumbel import gumbel_search
class HybridAgent:
    def __init__(self, agent, *, mode, endgame, search):
        assert mode == "always" and endgame
        self.agent, self.search, self.telemetry = agent, search, {}
    def select_action(self, obs, mask):
        return gumbel_search(obs, mask, self.agent.decide(obs,mask), self.agent, self.rng, self.search).action
""")
    (repo/"eval/splendor_zero_adapter.py").write_text("""
class Mask:
    def __init__(self, mask):
        self.bits = sum(1 << i for i, enabled in enumerate(mask) if enabled)
    def actions(self):
        return (i for i in range(149) if self.bits & (1 << i))
class ArenaAdapter:
    def __init__(self, catalog, cards, nobles, policy):
        assert len(catalog.cards) == len(cards) == 90
        assert len(catalog.nobles) == len(nobles) == 10
        for card, (tier, color, points, cost) in zip(catalog.cards, cards):
            assert (card.level, card.color, card.points, card.cost) == (tier, 4-color, points, tuple(cost[::-1]))
        for noble, (points, req) in zip(catalog.nobles, nobles):
            assert (noble.points, noble.requirements) == (points, tuple(req[::-1]))
        self.policy = policy
    def __call__(self, obs, mask, rng):
        assert len(obs) == 494 and len(mask) == 149
        import random
        return self.policy(obs, Mask(mask), random.Random(int.from_bytes(rng.bytes(8),"little")))
""")
    checkpoint = tmp_path/"wave.pt"
    checkpoint.write_bytes(b"fake")
    cmd = [sys.executable, str(ROOT/"scripts/plugins/arkenstone_worker.py"),
           "--arkenstone-repo", str(repo), "--checkpoint", str(checkpoint),
           "--device", "cpu", "--amp", "--simulations", "13", "--c-scale", "0.3",
           "--c-visit", "17", "--candidates", "6", "--auto-candidates",
           "--q-norm", "minmax", "--gumbel-scale", "0.2", "--progressive-widening", "--endgame-solver"]
    with Plugin(cmd, timeout=15) as worker:
        cfg = worker.info["config"]
        assert worker.info["name"] == "Arkenstone"
        assert cfg["determinization_pool"] == 4 and cfg["simulations"] == 13
        assert cfg["checkpoint_sha256"] == hashlib.sha256(b"fake").hexdigest()
        worker.game_start(0, 7, 0)
        d = decision()
        assert d.mask[worker.choose(d, np.random.default_rng(7))]
        worker.game_end(dict(outcome=[1.,0.],scores=[15,10]))
