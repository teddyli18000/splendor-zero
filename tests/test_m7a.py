import numpy as np
import torch

from splendor_zero.engine import GameBatch
from splendor_zero.nn import SetAttention,ModelConfig
from splendor_zero.nn.v4 import winner_tables,winner_probabilities,hl_target
from splendor_zero.train import train_step
from splendor_zero.train.replay import DENSE_DTYPE,DENSE_POOL_DTYPE
from splendor_zero.train.persistence import PersistentReplay
from splendor_zero.train.selfplay import selfplay
from splendor_zero.train.dense import SurpriseSampler,opponent_label
from splendor_zero.train.muon import MuonAdamW
from splendor_zero.search import SearchConfig


def test_winner_subsets_and_hl():
    membership,shares = winner_tables()
    for n in (2,3,4):
        live = torch.arange(4)[None]<n
        masked = winner_probabilities(torch.zeros(1,15),live,membership)
        assert (masked>-1e8).sum()==2**n-1
        torch.testing.assert_close(masked.softmax(-1)@shares,live.float()/n)
        for bits in range(1,2**n):
            row = shares[bits-1]
            assert row.sum().item()==1.
            assert ((row>0)==membership[bits-1].bool()).all()
    for bins,low,values in [(49,-24,[-100,-24,0,24,100]),(34,0,[0,15,32,33,100])]:
        target = hl_target(torch.tensor(values),bins,low)
        torch.testing.assert_close(target.sum(-1),torch.ones(len(values)))
        assert (target>=0).all()
        assert target[0,0]>=.5 and target[-1,-1]>.99


def test_reserve_equivariance_and_hidden_bitwise():
    game=GameBatch(2,[7])
    game.step([27])
    game.step([15])
    game.step([16])
    obs,mask=map(torch.tensor,game.observations())
    model=SetAttention(ModelConfig(32,1,4,4)).eval()
    with torch.no_grad():
        expected=model(obs,mask)
        changed=obs.clone()
        actor=int(obs[0,1])
        base=34+115*actor+103
        changed[:,base:base+6]=obs[:,base:base+6].reshape(1,2,3).flip(1).reshape(1,6)
        swapped=mask.clone()
        swapped[:,[12,13]]=mask[:,[13,12]]
        actual=model(changed,swapped)
        logits=expected[0].clone()
        logits[:,[12,13]]=expected[0][:,[13,12]]
        torch.testing.assert_close(actual[0],logits,rtol=1e-5,atol=2e-5)
        torch.testing.assert_close(actual[1],expected[1])
    game=GameBatch(2,[8])
    game.step([27])
    obs,mask=map(torch.tensor,game.observations())
    changed=obs.clone()
    changed[:,34+103]=12
    with torch.no_grad():
        assert all(torch.equal(a,b) for a,b in zip(model(obs,mask),model(changed,mask)))


class Fixed(torch.nn.Module):
    def forward(self,obs,mask):
        return (-torch.arange(149).float().expand(len(obs),-1)/100).masked_fill(~mask.bool(),-1e9),torch.tensor([.5,.5,0.,0.]).expand(len(obs),-1),None,None


def test_native_dense_rows_and_training(tmp_path):
    replay=PersistentReplay(4096,tmp_path,dense=True,surprise=True)
    stats=selfplay(Fixed(),replay,np.random.default_rng(7),torch.device("cpu"),games=5,pool_slots=4,
                   double_buffer=True,fast=2,full=4,full_prob=.5,endgame_cert=True,config=SearchConfig(crn=True))
    assert stats["completed"]>0
    rows=replay.data[:replay.size]
    assert DENSE_POOL_DTYPE.itemsize==1281+150
    assert rows.dtype==DENSE_DTYPE
    visited=rows["q_visits"]>0
    assert visited.any() and (~rows["has_policy"]).any()
    assert not visited[~rows["has_policy"]|rows["is_cert"]].any()
    assert (rows["q_actions"][~visited]==255).all()
    i,j=np.where(visited)
    assert rows["mask"][i,rows["q_actions"][i,j]].all()
    assert ((rows["q_values"][visited]>=0)&(rows["q_values"][visited]<=1)).all()
    assert (rows["q_visits"].sum(-1)[visited.any(-1)]==4).all()
    assert rows["short_valid"].any()
    assert (rows["opp_action"]!=255).any()
    assert not rows["extension_version"].any()
    if rows["is_cert"].any():
        cert=rows[rows["is_cert"]]
        assert (cert["policy"].sum(-1)==1).all() and (cert["root_kl"]==0).all()
        assert (cert["value"][:,0]==1).all()
    state=replay.snapshot()
    restored=PersistentReplay(4096,tmp_path,state,dense=True,surprise=True)
    assert restored.restored and restored.schema=="m7-v4"
    np.testing.assert_array_equal(restored.data,replay.data)
    np.testing.assert_array_equal(restored.sample(100,np.random.default_rng(2)),replay.sample(100,np.random.default_rng(2)))
    model=SetAttention(ModelConfig(32,1,4,4))
    for optim in (torch.optim.AdamW(model.parameters()),MuonAdamW(model,3e-4,.01)):
        metrics=train_step(model,optim,restored,np.random.default_rng(8),torch.device("cpu"),32,
                           short_weight=.1,opponent_weight=.05)
        assert all(np.isfinite(v) for v in metrics.values())
        assert metrics["action_q"]>0 and metrics["opponent"]>0
        assert model.winner.weight.grad.abs().sum()>0
        assert model.action_q.buy.weight.grad is not None
        assert model.encoder[0].gates.weight.grad.abs().sum()>0


def test_surprise_mixture():
    data=np.zeros(4,dtype=DENSE_DTYPE)
    data["has_policy"]=True
    data["root_kl"]=[0,1,2,10]
    sampler=SurpriseSampler(4,block=2)
    sampler.update(data,0,4)
    w=np.array([.5,1,1.5,2.])
    expected=.3/4+.7*w/w.sum()
    draws=sampler.sample(50000,4,np.random.default_rng(7))
    np.testing.assert_allclose(np.bincount(draws,minlength=4)/len(draws),expected,atol=.01)


def test_v4_static_graph():
    model=SetAttention(ModelConfig(32,1,4,4)).eval()
    obs,mask=map(torch.tensor,GameBatch(2,[7,8]).observations())
    compiled=torch.compile(model,backend="eager",fullgraph=True,dynamic=False)
    with torch.no_grad():
        for a,b in zip(model(obs,mask),compiled(obs,mask)):
            torch.testing.assert_close(a,b)


def test_opponent_chain_preserves_negative_conflict_in_2p():
    model = SetAttention(ModelConfig(32, 1, 4, 4)).eval()
    obs, _ = map(torch.tensor, GameBatch(2, [7]).observations())
    # Give opponent (relative seat 1, absolute seat 1 when actor=0) exact gems
    # to buy board card 0, which spends gems also needed by board card 1.
    obs = obs.clone()
    c0 = int(obs[0, 22])
    # Set opponent gems to cost of c0 so c0 is affordable and buying c0 spends gems.
    opp_base = 34 + 115 * (1 - int(obs[0, 1]))
    obs[0, opp_base:opp_base + 5] = model.costs[c0].to(torch.uint8)
    # Pick a second board card c1 that shares at least one required cost color with c0.
    for cid in range(90):
        if cid != c0 and (torch.minimum(model.costs[c0], model.costs[cid]).sum() >= 2):
            obs[0, 23] = cid
            break
    from splendor_zero.nn import relative_players
    blocks, live = relative_players(obs)
    board_ids = obs[:, 22:34].long()
    reserves = blocks[:, :, 103:112].reshape(1, 4, 3, 3)
    ids, tier, hidden = reserves.unbind(-1)
    visible = (ids != 255) & ((hidden == 0) | (model.seat_eye[0, :, None] == 1)) & live[:, :, None] & (tier != 0)
    visible_ids = torch.where(visible, ids, 255).long()
    ids_all = torch.cat((board_ids, visible_ids.reshape(1, 12)), 1)
    noble_ids = obs[:, 17:22].long()
    padding = torch.cat((
        torch.zeros(1, 1, dtype=torch.bool),
        board_ids == 255,
        ((tier == 0) | ~live[:, :, None]).reshape(1, 12),
        noble_ids == 255, ~live, torch.zeros(1, 5, dtype=torch.bool),
    ), 1)
    with torch.no_grad():
        _, _, _, phi, _ = model.domain(
            obs, blocks, live, ids_all, tier, noble_ids,
            model.cards, model.costs, model.requirements, padding,
        )
    # Channel 7 is opponent chain embedded at (1..25, 1..25); entry (1, 2) is (c0 -> c1).
    assert phi[0, 7, 1, 2].item() < 0


def test_opponent_label_and_surprise_safety():
    cur = np.full(494, 255, dtype=np.uint8)
    fut = np.full(494, 255, dtype=np.uint8)
    cur[0] = fut[0] = 2
    cur[1], fut[1] = 0, 1
    cur[22:34] = np.arange(10, 22, dtype=np.uint8)
    fut[22:34] = np.arange(10, 22, dtype=np.uint8)
    # Card 15 moved from slot 5 to slot 2 in future; buy/reserve maps back to slot 5.
    fut[22 + 2] = 15
    assert opponent_label(cur, fut, 2) == 5
    assert opponent_label(cur, fut, 15 + 2) == 15 + 5
    # Newly refilled card not on current board -> class 149 (unknown).
    fut[22 + 0] = 88
    assert opponent_label(cur, fut, 0) == 149
    # Public vs blind opponent reserve.
    base = 34 + 115 * 1 + 103
    cur[base:base + 3] = [40, 2, 0]
    cur[base + 3:base + 6] = [255, 3, 1]
    fut[base:base + 3] = [40, 2, 0]
    fut[base + 3:base + 6] = [77, 3, 1]
    assert opponent_label(cur, fut, 12) == 12
    assert opponent_label(cur, fut, 13) == 149
    # Semantic take/pass action passes through; non-main >60 -> 149.
    assert opponent_label(cur, fut, 35) == 35
    assert opponent_label(cur, fut, 60) == 60
    assert opponent_label(cur, fut, 61) == 149
    # SurpriseSampler handles NaN root_kl and partial fill cleanly.
    data = np.zeros(8, dtype=DENSE_DTYPE)
    data["has_policy"][:3] = True
    data["root_kl"][:3] = [np.nan, np.inf, 1.0]
    sampler = SurpriseSampler(8, block=2)
    sampler.update(data, 0, 3)
    draws = sampler.sample(200, 3, np.random.default_rng(0))
    assert ((draws >= 0) & (draws < 3)).all()


def test_v4_relu2_activation():
    model = SetAttention(ModelConfig(32, 1, 4, 4, "relu2")).eval()
    obs, mask = map(torch.tensor, GameBatch(2, [7, 8]).observations())
    compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
    with torch.no_grad():
        for a, b in zip(model(obs, mask), compiled(obs, mask)):
            torch.testing.assert_close(a, b)
