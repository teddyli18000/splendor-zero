"""SplendorFormer: equivariant context-conditioned scalar relations."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from splendor_zero.data import CARDS
from splendor_zero.nn.relations import GemPolicy, color_features

RELATIONS = 16
GROUPS = 7
MARGIN_BINS = 49
TURN_BINS = 34


def group_pool(x, groups):
    return (groups @ x) / groups.sum(-1, keepdim=True).clamp_min(1)


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True)+1e-6)).to(x.dtype) * self.weight.to(x.dtype)


class SquareReLU(nn.Module):
    def forward(self, x):
        return F.relu(x).square()


class ECRA(nn.Module):
    def __init__(self, d, heads, activation, rank=4):
        super().__init__()
        self.heads, self.width, self.rank = heads, d//heads, rank
        self.norm1, self.norm2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.project = nn.Linear(d,d,bias=False)
        self.temperature = nn.Parameter(torch.zeros(heads))
        self.context = nn.Sequential(nn.Linear(GROUPS*d,d),nn.GELU())
        self.gates = nn.Linear(d, heads*RELATIONS)
        self.uv = nn.Linear(d,2*heads*rank,bias=False)
        self.modulate = nn.Linear(d,2*heads*rank)
        nn.init.zeros_(self.gates.weight)
        nn.init.constant_(self.gates.bias,.1)
        nn.init.zeros_(self.modulate.weight)
        nn.init.zeros_(self.modulate.bias)
        self.ffn = nn.Sequential(nn.Linear(d,3*d//2),nn.GELU() if activation=="gelu" else SquareReLU(),nn.Linear(3*d//2,d))

    def forward(self, x, phi, groups, padding):
        b,t,d = x.shape
        z = self.norm1(x)
        context = self.context(group_pool(z,groups).flatten(1))
        gates = self.gates(context).reshape(b,self.heads,RELATIONS)
        bias = (gates.float() @ phi.float().flatten(2)).reshape(b,self.heads,t,t)
        uv = self.uv(z).reshape(b,t,2,self.heads,self.rank)
        uv = uv * (1+self.modulate(context).reshape(b,1,2,self.heads,self.rank).tanh())
        u,vbias = uv.permute(2,0,3,1,4).unbind(0)
        bias = bias + (u @ vbias.transpose(-1,-2)).float()/math.sqrt(self.rank)
        q,k,v = self.qkv(z).reshape(b,t,3,self.heads,self.width).permute(2,0,3,1,4).unbind(0)
        def normalize(x):
            return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)).to(x.dtype)
        scale = (.5+self.temperature.sigmoid()) / math.sqrt(self.width)
        scores = (normalize(q) @ normalize(k).transpose(-1,-2)).float()*scale[None,:,None,None]
        weights = (scores+bias).masked_fill(padding[:,None,None,:],-1e9).softmax(-1).to(v.dtype)
        x = x+self.project((weights @ v).transpose(1,2).reshape(b,t,d))
        return x+self.ffn(self.norm2(x))


def winner_tables():
    membership = ((torch.arange(1,16)[:,None] >> torch.arange(4)) & 1).float()
    return membership, membership / membership.sum(-1,keepdim=True)


def winner_probabilities(logits, live, membership):
    valid = ~(membership.bool()[None] & ~live[:,None]).any(-1)
    return logits.float().masked_fill(~valid,-1e9)


def hl_target(values, bins, low, tail=False, sigma=.75):
    # CDF integration at bin edges, with both exterior tails absorbed.
    edges = torch.arange(bins-1,device=values.device,dtype=torch.float32)+low+.5
    cdf = .5*(1+torch.erf((edges[None]-values.float()[:,None])/(sigma*math.sqrt(2))))
    return torch.diff(F.pad(cdf,(1,0),value=0),dim=-1) if bins==1 else torch.cat((cdf[:,:1],cdf[:,1:]-cdf[:,:-1],1-cdf[:,-1:]),-1)


class Domain(nn.Module):
    """All identity-dependent inputs come from the actor-visible catalog."""
    def __init__(self,d):
        super().__init__()
        groups = torch.zeros(90,36)
        for i,(tier,bonus,points,_) in enumerate(CARDS):
            j=(tier-1)*12
            groups[i,j+bonus]=groups[i,j+5+points]=groups[i,j+11]=1
        self.register_buffer("unseen_groups",groups,persistent=False)
        self.color = nn.Sequential(nn.Linear(29,d),nn.GELU(),nn.Linear(d,d))
        self.global_extra = nn.Linear(40,d)
        self.card_extra = nn.Linear(20,d)
        self.pre = nn.Linear(GROUPS*d,d)

    def forward(self, obs, blocks, live, ids_all, tier, noble_ids, card_table, costs, requirements, padding):
        b = obs.shape[0]
        present = ids_all != 255
        noble_live = noble_ids != 255
        card = card_table[ids_all]
        bonus = card[...,5:10]
        cost = costs[ids_all].float()
        discount = blocks[...,6:11].float()
        gems = blocks[...,:5].float()
        gold = blocks[...,5].float()
        # A card is accessible to any live player on the board, or to its
        # own reserve owner only. Hidden opponent identities never enter.
        owner = torch.arange(4,device=obs.device).repeat_interleave(3)
        access = torch.cat((live[:,None].expand(-1,12,-1),
                            live[:,None] & (owner[None,:,None]==torch.arange(4,device=obs.device)[None,None,:])),1)
        access = access & present[:,:,None]
        price = (cost[:,:,None]-discount[:,None]).clamp_min(0)
        missing = (price-gems[:,None]).clamp_min(0)
        deficit = (missing.sum(-1)-gold[:,None]).clamp_min(0)
        affordable = (deficit==0)&access
        # Fixed-discount relaxation: collecting at most three gems per
        # complete turn, then one purchase. Not a bound with future discounts.
        turns = 1+torch.ceil(deficit/3)
        noble_need = (requirements[noble_ids].float()[:,:,None]-discount[:,None]).clamp_min(0)
        noble_need = noble_need*noble_live[:,:,None,None]
        noble_total = noble_need.sum(-1)
        # One added discount can reduce each visible noble requirement by one.
        gain = torch.einsum("bci,bnpi->bcnp",bonus,(noble_need>0).float())
        gain = gain*noble_live[:,None,:,None]
        eligible_after = ((noble_total[:,None]-gain)==0)&noble_live[:,None,:,None]
        marginal = gain.sum(2)
        points = card[...,11]*5
        immediate = (points[:,:,None]+3*eligible_after.any(2).float())*affordable
        card_extra = torch.stack((deficit/35, affordable.float(),turns/13,
                                  marginal/5,immediate/8),-1)*access[...,None]
        card_extra = self.card_extra(card_extra.flatten(2))*present[...,None]
        # Unseen pool contains hidden reserves as well as future deck cards.
        known = ((blocks[...,13:103]!=0)&live[...,None]).any(1)
        seen = torch.zeros(b,91,device=obs.device,dtype=torch.long)
        index = ids_all.clamp_max(90)
        seen = seen.scatter(1,index,torch.ones_like(index))
        unknown = ~(known|(seen[:,:90]!=0))
        counts = (unknown.float() @ self.unseen_groups).reshape(b,3,12)
        market = card[:,:12,5:10].reshape(b,3,4,5).sum(2)
        noble_color = noble_need.sum(1).transpose(1,2)/20
        buy_color = torch.einsum("bci,bcp->bip",bonus,affordable.float())/15
        colors = self.color(torch.cat((color_features(obs,blocks,live,card[:,:12]),
                                      market.transpose(1,2)/4,counts[:,:,:5].transpose(1,2)/12,
                                      noble_color*live[:,None],buy_color,
                                      (counts[:,:,11]/40)[:,None].expand(-1,5,-1)), -1))
        # Safe race lower bound in the frozen market: no turn earns > max
        # accessible printed card points + 3 noble points (including pass).
        max_points = (points[:,:,None]*access).amax(1)+3
        race = torch.ceil((15-blocks[...,11].float()).clamp_min(0)/max_points)*live
        glob = self.global_extra(torch.cat((counts.flatten(1)/40,race/15),-1))

        # Card-to-card discount synergy. If the first purchase is affordable,
        # deduct its exact colored payment and shared gold before evaluating
        # the second purchase; otherwise just encode the marginal discount.
        # Per-player matrices are reduced to own and strongest opponent.
        payment = torch.minimum(price,gems[:,None])
        after_gems = gems[:,None]-payment
        after_gold = (gold[:,None]-(price-payment).sum(-1)).clamp_min(0)
        remaining = (cost[:,None,:,None,:]-discount[:,None,None]-bonus[:,:,None,None,:]).clamp_min(0)
        after_missing = (remaining-after_gems[:,:,None]).clamp_min(0).sum(-1)
        after_deficit = (after_missing-after_gold[:,:,None]).clamp_min(0)
        chain = (deficit[:,None]-after_deficit)/35
        marginal_chain = torch.einsum("bci,bjpi->bcjp",bonus,(missing>0).float())/35
        chain = torch.where(affordable[:,:,None],chain,marginal_chain)
        chain = chain*(access[:,:,None]&access[:,None])
        diagonal = torch.eye(24,device=obs.device,dtype=torch.bool)
        chain = chain.masked_fill(diagonal[None,:,:,None],0)
        own_short = missing[:,:,0]/7*present[...,None]
        def embed(m, i,j):
            return F.pad(m,(j,39-j-m.shape[-1],i,39-i-m.shape[-2]))
        phi = torch.stack((
            embed(cost/7,1,34),embed(bonus,1,34),embed(own_short,1,34),
            embed((cost/7).transpose(1,2),34,1),embed(bonus.transpose(1,2),34,1),
            embed(own_short.transpose(1,2),34,1),
            embed(chain[...,0],1,1),embed(chain[...,1:].amax(-1),1,1),
            embed(gain[...,0]*access[:,:,0,None],1,25),
            embed((gain[...,1:]*access[:,:,None,1:]).amax(-1),1,25),
            embed(affordable.transpose(1,2).float(),30,1),
            embed((deficit/35*access).transpose(1,2),30,1),
            embed(affordable.float(),1,30),
            embed((noble_total/20*live[:,None]).transpose(1,2),30,25),
            embed(noble_total/20*live[:,None],25,30),
            embed((gems/10+discount/18)*live[...,None],30,34),
        ),1)
        valid = ~padding
        phi = phi*valid[:,None,:,None]*valid[:,None,None,:]
        card_tiers = torch.cat((obs.new_tensor([1]*4+[2]*4+[3]*4)[None].expand(b,-1),tier.reshape(b,12)),1)
        groups = torch.stack((
            F.pad(valid[:,:1],(0,38)),
            *(F.pad((card_tiers==t)&valid[:,1:25],(1,14)) for t in (1,2,3)),
            F.pad(valid[:,30:34],(30,5)),F.pad(valid[:,25:30],(25,9)),F.pad(valid[:,34:],(34,0))
        ),1).float()
        return colors,glob,card_extra,phi,groups


class ActionHead(nn.Module):
    def __init__(self,d,opponent=False):
        super().__init__()
        self.buy = nn.Linear(d,1)
        self.reserve = nn.Linear(d,1)
        self.claim = nn.Linear(d,1)
        self.gems = GemPolicy(d)
        self.unknown = nn.Linear(d,1) if opponent else None

    def forward(self,out,opponent=False):
        g,board,noble = out[:,0],out[:,1:13],out[:,25:30]
        reserve = out[:,16:19] if opponent else out[:,13:16]
        values = torch.cat((self.buy(board).squeeze(-1),self.buy(reserve).squeeze(-1),
                            self.reserve(board).squeeze(-1),self.gems(out[:,34:],g),
                            self.claim(noble).squeeze(-1)),-1).float()
        return torch.cat((values,self.unknown(g).float()),-1) if opponent else values
