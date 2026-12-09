import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from splendor_zero import _engine
from splendor_zero.engine import GameBatch
from splendor_zero.nn import ModelConfig, SetAttention, relative_players
from splendor_zero.nn.relations import color_features
from splendor_zero.nn.onnx_runtime import load_checkpoint
from splendor_zero.train.ema import EMA
from splendor_zero.train.replay import Replay, OWNERSHIP_DTYPE, SAMPLE_DTYPE
from splendor_zero.train.persistence import PersistentReplay
from splendor_zero.train.selfplay import selfplay
from splendor_zero.train import train_step


def test_color_market_and_structured_actions():
    model = SetAttention(ModelConfig(32, 1, 4, 3))
    obs, mask = map(torch.tensor, GameBatch(2, [42]).observations())
    blocks, live = relative_players(obs)
    cards = model.cards[obs[:,22:34].long()]
    feat = color_features(obs, blocks, live, cards)
    assert feat.shape == (1,5,12)
    torch.testing.assert_close(feat[0,:,9], cards[0,4:,:5].sum(0)/8)
    torch.testing.assert_close(feat[0,:,10], cards[0,:,:5].amax(0))
    torch.testing.assert_close(feat[0,:,11], cards[0,:,5:10].sum(0)/12)
    counts = torch.tensor(_engine.gem_action_counts(),dtype=torch.float32)
    assert counts.shape == (113,6)
    torch.testing.assert_close(model.gem_policy.counts,counts[:,:5])
    assert counts[25].tolist() == [2,0,0,0,0,0]
    assert counts[35].tolist() == [0,0,0,0,0,1]
    # Turn off all other terms; verify color counts and separate gold projection
    # produce exactly the native action's semantic sum.
    with torch.no_grad():
        for p in model.gem_policy.parameters():
            p.zero_()
        model.gem_policy.linear.weight[:,0] = 1
        model.gem_policy.gold.bias.fill_(7)
    color = torch.zeros(1,5,32)
    color[0,:,0] = torch.arange(1,6,dtype=torch.float32)
    actual = model.gem_policy(color,torch.zeros(1,32))
    expected = counts @ torch.arange(1,7,dtype=torch.float32)
    expected += counts[:,5]
    torch.testing.assert_close(torch.cat((actual[0,3:33],actual[0,34:])),expected)


def test_ownership_heads_inference_skip_and_gradients():
    model = SetAttention(ModelConfig(32,1,4,3))
    obs, mask = map(torch.tensor,GameBatch(3,[7,8]).observations())
    calls = []
    hook = model.card_ownership.register_forward_hook(lambda *args: calls.append(1))
    plain = model(obs,mask)
    assert not calls
    out = model(obs,mask,ownership=True)
    hook.remove()
    assert calls == [1]
    for a,b in zip(plain,out[:4]):
        torch.testing.assert_close(a,b)
    assert out[4].shape == (2,12,9) and out[5].shape == (2,5,5)
    assert (out[4][...,[3,7]] == -1e9).all() and (out[5][...,3] == -1e9).all()
    replay = Replay(2,ownership=True)
    for i in range(2):
        labels = np.full(17,255,np.uint8)
        labels[:12] = 8
        labels[12:16] = 4
        replay.append(obs[i].numpy(),mask[i].numpy(),None,[1,0,0,0],5,2,False,labels)
    metrics = train_step(model,torch.optim.AdamW(model.parameters()),replay,np.random.default_rng(7),
                         torch.device("cpu"),2)
    assert metrics["ownership"] > 0
    assert model.card_ownership.weight.grad.abs().sum() > 0
    assert model.noble_ownership.weight.grad.abs().sum() > 0
    assert model.relations.weights.grad.abs().sum() > 0
    assert model.gem_policy.linear.weight.grad is not None


def test_pool_ownership_and_schema(tmp_path):
    # A deterministic fixed policy reaches the end quickly; native labels
    # must never refer to inactive seats or empty slots.
    class Fixed(torch.nn.Module):
        def forward(self,obs,mask):
            logits = -torch.arange(149).float().expand(len(obs),-1)/100
            return logits.masked_fill(~mask.bool(),-1e9),torch.tensor([.5,.5,0,0]).expand(len(obs),-1),None,None
    for slots in (0,2):
        replay = Replay(2048,ownership=True)
        stats = selfplay(Fixed(),replay,np.random.default_rng(7),torch.device("cpu"),
                         games=3,pool_slots=slots,fast=2,full=4,limit=200)
        assert stats["completed"] > 0
        rows = replay.data[:replay.size]
        card,noble = rows["ownership"][:,:12],rows["ownership"][:,12:]
        np.testing.assert_array_equal(card==255,rows["obs"][:,22:34]==255)
        np.testing.assert_array_equal(noble==255,rows["obs"][:,17:22]==255)
        assert set(np.unique(card)) <= {0,1,4,5,8,255}
        assert set(np.unique(noble)) <= {0,1,4,255}
        assert (card<8).any()
    old = PersistentReplay(4,tmp_path)
    old_state = old.snapshot()
    new = PersistentReplay(4,tmp_path,old_state,ownership=True)
    assert not new.restored
    assert new.nbytes == 4*983 and SAMPLE_DTYPE.itemsize == 966
    new.data["ownership"] = 8
    new.cursor,new.size = 2,2
    state = new.snapshot()
    resumed = PersistentReplay(4,tmp_path,state,ownership=True)
    assert resumed.restored and resumed.dtype == OWNERSHIP_DTYPE
    np.testing.assert_array_equal(new.data,resumed.data)


def test_ema_preferred_on_load(tmp_path):
    model = SetAttention(ModelConfig(32,1,4,3))
    ema = EMA(model,.5)
    initial = next(model.parameters()).detach().clone()
    with torch.no_grad():
        next(model.parameters()).add_(2)
    ema.update()
    torch.testing.assert_close(next(ema.model.parameters()),initial+1)
    path = tmp_path/"model.pt"
    torch.save(dict(config=dict(d_model=32,layers=1,heads=4,arch_version=3),
                    model=model.state_dict(),ema_model=ema.state_dict()),path)
    loaded = load_checkpoint(path)
    torch.testing.assert_close(loaded.state_dict(),ema.state_dict())


def test_teacher_warm_start(tmp_path):
    teacher = SetAttention(ModelConfig(32,1,4,2))
    path = tmp_path/"teacher.pt"
    torch.save(dict(config=dict(d_model=32,layers=1,heads=4,arch_version=2),
                    model=teacher.state_dict()),path)
    output = tmp_path/"student"
    script = Path(__file__).resolve().parents[1]/"scripts"/"train.py"
    env = dict(os.environ,OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",RAYON_NUM_THREADS="2")
    result = subprocess.run([sys.executable,str(script),"--smoke","--auto-resume",
                             "--teacher-checkpoint",str(path),"--output",str(output)],
                            env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=60)
    assert result.returncode == 0,result.stdout
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    waves = [row for row in rows if "updates" in row]
    assert len(waves)==2 and waves[0]["teaching"] and not waves[1]["teaching"]
    assert waves[0]["teacher_done"]==waves[1]["teacher_done"]==4
    state = torch.load(output/"latest.pt",weights_only=False)
    assert state["config"]["arch_version"]==3 and state["teacher_done"]==4
    assert state["ema_model"] is not None and state["replay_schema"]=="m6b-replay-983-v2"


def test_v3_static_graph_capture():
    model = SetAttention(ModelConfig(32,1,4,3)).eval()
    obs,mask = map(torch.tensor,GameBatch(2,[7,8]).observations())
    compiled = torch.compile(model,backend="eager",fullgraph=True,dynamic=False)
    with torch.no_grad():
        for a,b in zip(model(obs,mask),compiled(obs,mask)):
            torch.testing.assert_close(a,b)
