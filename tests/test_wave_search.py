"""Single-game Gumbel and per-game cache regression tests."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from splendor_zero import _engine
from splendor_zero.arena.agents import Neural
from splendor_zero.engine import GameBatch
from splendor_zero.inference import SplendorAgent
from splendor_zero.nn import ModelConfig, SetAttention
from splendor_zero.search import SearchConfig

ROOT = Path(__file__).resolve().parents[1]


def fixed(obs, mask):
    # Row-specific outputs independent of batch size.
    offset = obs.astype(np.uint32).sum(1)
    p = ((offset[:, None] + np.arange(149)[None, :] * 7) % 47).astype(np.float32) / 20
    v = (offset % 71).astype(np.float32) / 100
    return p, np.stack((v, 1-v, v*0, v*0), -1)


def run_wave(row, width, budget=128):
    search = _engine.observation_wave_search(row.tobytes(), budget, 7, True,
                                              SearchConfig(gumbel_scale=0).native([16]), width)
    batches = []
    while True:
        ids, rows, masks = search.request()
        if not ids:
            break
        batches.append(len(ids))
        p,v = fixed(np.frombuffer(rows,np.uint8).reshape(-1,494),
                    np.frombuffer(masks,np.uint8).reshape(-1,149))
        search.accept(p.astype("<f4").tobytes(),v.astype("<f4").tobytes())
    assert search.partial_choice()[1] == budget
    return search.results(), batches


def test_wave_python_transport():
    obs,mask = GameBatch(2,[7]).observations()
    serial,one = run_wave(obs[0],1)
    wave,many = run_wave(obs[0],16)
    assert serial == wave and mask[0,wave[0][0]]
    assert max(one)==1 and max(many)>1 and len(many)<len(one)
    assert sum(many)==sum(one)
    print("WAVE leaf rows",sum(many),"serial batches",len(one),"wave batches",len(many),"max batch",max(many))


def test_neural_per_game_cache():
    model = SetAttention(ModelConfig(32,1,4,3)).eval()
    obs,mask = GameBatch(2,[7]).observations()
    agent = Neural(model, torch.device("cpu"),16, config=SearchConfig(gumbel_scale=0, crn=True))
    decision = SimpleNamespace(obs=obs[0],mask=mask[0])
    agent.start_game(1)
    first = agent.choose(decision,np.random.default_rng(7))
    calls = agent._evaluator.requests
    misses = agent._cache.cache_misses
    assert misses>0 and mask[0,first]
    second = agent.choose(decision,np.random.default_rng(7))
    assert first==second and agent._evaluator.requests==calls
    assert agent._cache.cache_misses==misses and agent._cache.cache_hits>0
    agent.start_game(2)
    assert not agent._cache.cache and agent._cache.cache_hits==agent._cache.cache_misses==0
    assert agent.choose(decision,np.random.default_rng(7))==first
    assert agent._evaluator.requests>calls


@pytest.mark.parametrize("mode",["puct","gumbel"])
def test_deployment_modes(mode):
    obs,mask = GameBatch(2,[7]).observations()
    agent = SplendorAgent(fixed,seconds=10,trees=2,sims_per_tree=8,
                          search=mode,crn=True,early_stop=False,endgame=False)
    action = agent.choose(obs[0],mask[0])
    assert mask[0,action] and agent.last["simulations"]==16
    # An expired whole-turn deadline never causes a new evaluation.
    misses = agent.cache_misses
    assert mask[0,agent.choose(obs[0],mask[0],deadline=agent.clock()-1)]
    assert agent.cache_misses==misses


def test_arena_cli_deploy_modes(tmp_path):
    path = tmp_path/"tiny.pt"
    model = SetAttention(ModelConfig(32,1,4,3))
    torch.save(dict(config=vars(model.config),model=model.state_dict()),path)
    out = tmp_path/"arena.json"
    cmd = [sys.executable,str(ROOT/"scripts/arena_match.py"),
           "--agent-a","deploy","--checkpoint-a",str(path),"--search-a","gumbel",
           "--agent-b","deploy","--checkpoint-b",str(path),"--search-b","puct",
           "--seconds-a","0.3","--seconds-b","0.3","--sims-a","4","--sims-b","4",
           "--trees-a","2","--trees-b","2","--wave-batch-size-a","4",
           "--pairs","1","--limit","8","--output",str(out)]
    result = subprocess.run(cmd,text=True,capture_output=True,timeout=60,
                            env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",RAYON_NUM_THREADS="2"))
    assert result.returncode==0,result.stdout+result.stderr
    data = json.loads(out.read_text())
    assert data["status"]=="complete" and data["pairs"]==1
    assert data["agent_a"]["search"]=="gumbel" and data["agent_b"]["search"]=="puct"
    assert data["agent_a"]["wave_batch_size"]==4
    assert len(data["games"])==2 and all(g["turns"]==8 for g in data["games"])
