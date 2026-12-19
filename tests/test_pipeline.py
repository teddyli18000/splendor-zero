"""Continuous A/B collection and wave-barrier learner regressions."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from splendor_zero.engine import GameBatch
from splendor_zero.nn import ModelConfig, SetAttention
from splendor_zero.search import PipelineEvaluator, SearchConfig
from splendor_zero.train import train_step
from splendor_zero.train.async_learner import AsyncLearner
from splendor_zero.train.ema import EMA
from splendor_zero.train.replay import Replay
from splendor_zero.train.schedule import ReplayBudget, lr_scheduler
from splendor_zero.train.selfplay import selfplay


class Fixed(torch.nn.Module):
    def forward(self, obs, mask):
        # Independent of batch shape and legal-mask padding.
        offset = obs.long().sum(-1)
        logits = ((offset[:, None] + torch.arange(149, device=obs.device)*7) % 47).float()/20
        v = (offset % 71).float()/100
        return logits.masked_fill(~mask.bool(), -1e9), torch.stack((v, 1-v, v*0, v*0), -1), None, None


class RecordingReplay(Replay):
    def __init__(self, capacity, ownership):
        super().__init__(capacity, ownership=ownership)
        self.records = []

    def append_packed(self, packed):
        self.records.append(packed)
        return super().append_packed(packed)


@pytest.mark.parametrize("ownership", [False, True])
@pytest.mark.parametrize("limit", [1, 200])
def test_continuous_ab_preserves_game_id_order(ownership, limit):
    outputs = []
    for slots, double in [(1, False), (5, False), (5, True), (2, True)]:
        replay = RecordingReplay(97, ownership)
        rng = np.random.default_rng(77)
        stats = selfplay(Fixed(), replay, rng, torch.device("cpu"), games=7,
                         pool_slots=slots, double_buffer=double, fast=2, full=4,
                         full_prob=.5, limit=limit, config=SearchConfig(crn=True))
        assert stats["active_pools"] == (2 if double else 1)
        assert stats["completed"]+stats["truncated"] == 7
        assert stats["simulations"] >= 2*stats["decisions"]
        assert stats["simulations"] <= 4*stats["decisions"]
        assert stats["eval_rows"] <= stats["simulations"] + stats["decisions"]
        assert stats["reorder_peak_games"] <= 7
        if limit == 1:
            assert stats["truncated"] == 7 and replay.size == 0
        else:
            assert stats["completed"] > 0 and replay.size == 97
        keys = ("completed","truncated","samples","full_samples","decisions","simulations",
                "mean_player_turns","policy_entropy","kl_target_prior","eval_rows")
        outputs.append((replay.records,replay.cursor,replay.size,
                        replay.data.tobytes() if replay.size else b"",
                        {k:stats[k] for k in keys},rng.bit_generator.state))
    assert all(o==outputs[0] for o in outputs[1:])


def test_async_learner_credit_and_frozen_actor():
    torch.manual_seed(5)
    device = torch.device("cpu")
    model = SetAttention(ModelConfig(32,1,4,3))
    actor = deepcopy(model).eval().requires_grad_(False)
    before = {k:v.clone() for k,v in actor.state_dict().items()}
    replay = Replay(97, ownership=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = lr_scheduler(optimizer, warmup_steps=2, cosine_steps=20)
    ema = EMA(model, .99)
    budget = ReplayBudget(.5, 3, completed=1, credit=1.5)
    rng = np.random.default_rng(17)
    with AsyncLearner(model,optimizer,scheduler,ema,replay,rng,device,budget,32,False) as learner:
        def admit(completed,samples):
            learner.admit(completed,samples)
            assert len(learner.pending) <= 2
        stats = selfplay(actor,replay,rng,device,games=4,pool_slots=3,
                         double_buffer=True,fast=2,full=4,full_prob=.5,
                         config=SearchConfig(crn=True),on_admit=admit)
        assert stats["completed"] >= 2
        expected = budget.updates(stats["completed"],stats["samples"],32)
        metrics = learner.finish()
        assert learner.issued == len(metrics) == expected > 0
        assert all(np.isfinite(v) for m in metrics for v in m.values())
    assert scheduler.last_epoch == expected
    assert any(not torch.equal(v,before[k]) for k,v in model.state_dict().items())
    torch.testing.assert_close(actor.state_dict(),before,rtol=0,atol=0)
    assert any(not torch.equal(v,before[k]) for k,v in ema.model.state_dict().items())
    actor.load_state_dict(model.state_dict())
    torch.testing.assert_close(actor.state_dict(),model.state_dict(),rtol=0,atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="local CUDA graph validation")
@pytest.mark.parametrize("arch",[3,4])
def test_cuda_static_graph_reads_new_weights_and_tail(arch):
    device = torch.device("cuda")
    torch.manual_seed(7)
    model = SetAttention(ModelConfig(32,1,4,arch)).to(device).eval().requires_grad_(False)
    evaluator = PipelineEvaluator(model,device,True,4,compile=True)
    rows,masks = GameBatch(2,[7,8])._native.observations()

    def check(n):
        obs = torch.from_numpy(np.frombuffer(rows,np.uint8).reshape(2,494)[:n].copy()).to(device)
        mask = torch.from_numpy(np.frombuffer(masks,np.uint8).reshape(2,149)[:n].copy()).to(device)
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            expected = model(obs,mask)[:2]
        actual = []
        for side in (0,1):
            p,v = evaluator.for_pool(side)((list(range(n)),rows[:n*494],masks[:n*149]))
            result = (torch.from_numpy(np.frombuffer(p,"<f4").reshape(n,149).copy()).to(device),
                      torch.from_numpy(np.frombuffer(v,"<f4").reshape(n,4).copy()).to(device))
            for a,b in zip(result,expected):
                torch.testing.assert_close(a,b,rtol=.04,atol=.04)
            actual.append(result[0].cpu())
        return actual

    old = check(2)
    graphs = [b.graph for b in evaluator.buffers]
    torch.manual_seed(8)
    updated = SetAttention(ModelConfig(32,1,4,arch)).to(device)
    model.load_state_dict(updated.state_dict())
    new = check(1)
    assert all(not torch.equal(a[:1],b) for a,b in zip(old,new))
    assert all(g is b.graph for g,b in zip(graphs,evaluator.buffers))
    assert evaluator.eval_rows == 6 and evaluator.padded_rows == 10


def test_frozen_benchmark_smoke(tmp_path):
    torch.manual_seed(7)
    model = SetAttention(ModelConfig(32,1,4,3))
    ckpt = tmp_path/"tiny.pt"
    torch.save(dict(config=vars(model.config),model=model.state_dict()),ckpt)
    out = tmp_path/"bench.json"
    script = Path(__file__).resolve().parents[1]/"scripts"/"bench_pipeline.py"
    result = subprocess.run([sys.executable,str(script),str(ckpt),"--device","cpu",
                             "--games","2","--slots","1","--waves","1",
                             "--fast","1","--full","2","--crn","--output",str(out)],
                            env=dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",RAYON_NUM_THREADS="2"),
                            text=True,capture_output=True,timeout=45)
    assert result.returncode == 0,result.stdout+result.stderr
    data = json.loads(out.read_text())
    assert data["config"]["model_config"]["arch_version"] == 3
    assert len(data["config"]["checkpoint_sha256"]) == 64
    assert [(w["pools"],w["warmup"]) for w in data["waves"]] == [(1,True),(1,False),(2,True),(2,False)]
    for row in data["waves"]:
        assert row["active_pools"] == row["pools"]
        assert row["completed"]+row["truncated"]==2
        assert row["simulations_per_second"] > 0
        assert row["nn_rows_per_second"] > 0
