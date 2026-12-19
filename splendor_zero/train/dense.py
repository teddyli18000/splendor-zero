"""M7A compact native supervision and trajectory-derived optional labels."""
import numpy as np


def opponent_label(current, future, action):
    # Future actor's main action, expressed in the current observation's
    # visible entity coordinates. Newly revealed/private IDs have no pointer.
    if action < 12 or 15 <= action < 27:
        slot = action if action < 12 else action-15
        card = future[22+slot]
        hit = np.flatnonzero(current[22:34] == card)
        return int(hit[0])+ (0 if action<12 else 15) if len(hit) else 149
    if 12 <= action < 15:
        actor = int(future[1])
        base = 34+115*actor+103
        card = future[base+3*(action-12)]
        reserve = current[base:base+9].reshape(3,3)
        hit = np.flatnonzero((reserve[:,0]==card)&(reserve[:,2]==0)&(card!=255))
        return 12+int(hit[0]) if len(hit) else 149
    return int(action) if action <= 60 else 149


def derive_labels(rows):
    n = len(rows)
    obs = rows["obs"]
    turns = obs[:,4:8].copy().view("<u4").reshape(-1).astype(np.int64)
    players = int(obs[0,0]) if n else 2
    actor = obs[:,1]
    action = rows["action"]
    opp = np.full(n,255,np.uint16)
    short = rows["value"].copy()
    valid = np.zeros(n,np.bool_)
    # Maintain next main action for each absolute seat and one visited
    # chosen-action Q per future complete global turn (2P only).
    next_main = [None]*players
    full_by_turn = {}
    for i in range(n-1,-1,-1):
        seat = int(actor[i])
        future = next_main[(seat+1)%players]
        if future is not None:
            opp[i] = opponent_label(obs[i],obs[future],int(action[future]))
        if players==2:
            # Weighted future root estimates, residual mass on the actual
            # terminal result. Never use same-turn microsteps twice.
            acc = np.zeros(4,np.float32)
            weight = 0.
            for delta in range(1,7):
                record = full_by_turn.get(int(turns[i])+delta)
                if record is not None:
                    other,q = record
                    p = q if other==seat else 1-q
                    w = .2*.8**(delta-1)
                    acc[:2] += w*np.array([p,1-p],np.float32)
                    weight += w
            if weight:
                short[i] = acc+(1-weight)*rows["value"][i]
                valid[i] = True
            hit = (rows["q_actions"][i]==action[i])&(rows["q_visits"][i]>0)
            if hit.any() and not rows["is_cert"][i]:
                full_by_turn[int(turns[i])] = (seat,float(rows["q_values"][i][hit][0]))
        if obs[i,2]==0:
            next_main[seat] = i
    return short,valid,opp


class SurpriseSampler:
    """A bounded two-level CDF: update touched blocks, not all replay rows."""
    def __init__(self,capacity,block=1024):
        self.block = block
        self.weights = np.zeros(capacity,np.float64)
        self.prefix = np.zeros(capacity,np.float64)
        self.mass = np.zeros((capacity+block-1)//block,np.float64)
        self.cdf = self.mass.copy()

    def update(self,data,start,count):
        if not count:
            return
        ids = (start+np.arange(count))%len(self.weights)
        kl = np.nan_to_num(data["root_kl"][ids].astype(np.float64),nan=0.,posinf=2.,neginf=0.)
        full = data["has_policy"][ids]&~data["is_cert"][ids]
        # Fixed generation-time transform, positive and capped at two.
        self.weights[ids] = np.where(full,np.clip(.5+.5*kl,.5,2),1.)
        for i in np.unique(ids//self.block):
            lo,hi = i*self.block,min((i+1)*self.block,len(self.weights))
            self.prefix[lo:hi] = np.cumsum(self.weights[lo:hi])
            self.mass[i] = self.prefix[hi-1]
        self.cdf = np.cumsum(self.mass)

    def sample(self,count,size,rng):
        ids = rng.integers(size,size=count)
        use = rng.random(count)<.7
        if use.any():
            draws = rng.random(int(use.sum()))*self.cdf[-1]
            blocks = np.minimum(np.searchsorted(self.cdf,draws,side="right"),len(self.cdf)-1)
            local = draws-np.where(blocks>0,self.cdf[np.maximum(blocks-1,0)],0.)
            chosen = np.empty(len(draws),np.int64)
            for b in np.unique(blocks):
                pick = blocks==b
                lo,hi = b*self.block,min((b+1)*self.block,len(self.weights))
                chosen[pick] = np.minimum(lo+np.searchsorted(self.prefix[lo:hi],local[pick],side="right"),min(hi,size)-1)
            ids[use] = chosen
        return ids
