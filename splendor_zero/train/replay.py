"""Fixed-width ring storage, allocated once; no Python objects per sample."""

import numpy as np

from splendor_zero.engine import OBS_SIZE, ACTION_COUNT
from splendor_zero.train.dense import derive_labels, SurpriseSampler


SAMPLE_DTYPE = np.dtype([
    ("obs", "u1", (OBS_SIZE,)),
    ("mask", "u1", (ACTION_COUNT,)),
    ("policy", "<f2", (ACTION_COUNT,)),
    ("value", "<f4", (4,)),
    ("turns_remaining", "<f4"),
    ("score_diff", "<f4"),
    ("has_policy", "?"),
])


# Native pool transport uses float32 policy, then NumPy converts to replay fp16.
POOL_DTYPE = np.dtype([(name, "<f4", (ACTION_COUNT,)) if name == "policy"
                       else (name, SAMPLE_DTYPE.fields[name][0])
                       for name in SAMPLE_DTYPE.names])


OWNERSHIP_DTYPE = np.dtype(SAMPLE_DTYPE.descr + [("ownership", "u1", (17,))])
OWNERSHIP_POOL_DTYPE = np.dtype(POOL_DTYPE.descr + [("ownership", "u1", (17,))])


DENSE_FIELDS = [
    ("action","u1"), ("is_cert","?"), ("root_kl","<f4"),
    ("q_actions","u1",(16,)), ("q_visits","<u4",(16,)), ("q_values","<f4",(16,)),
]
DENSE_POOL_DTYPE = np.dtype(OWNERSHIP_POOL_DTYPE.descr+DENSE_FIELDS)
DENSE_DTYPE = np.dtype(OWNERSHIP_DTYPE.descr+[
    (name,"<f2",shape) if name=="q_values" else (name,kind,*rest)
    for name,kind,*rest in DENSE_FIELDS for shape in [rest[0] if rest else ()]
]+[
    ("short_target","<f2",(4,)),("short_valid","?"),("opp_action","<u2"),
    # Version zero = absent; reserved M7C interval targets, no current loss.
    ("extension_version","u1"),("criticality","<f2",(12,2)),("deadline","<f2",(2,2))
])


class Replay:
    def __init__(self, capacity, path=None, ownership=False, dense=False, surprise=False):
        if capacity <= 0:
            raise ValueError("positive replay capacity required")
        self.capacity = capacity
        self.dense = dense
        self.ownership = ownership or dense
        self.dtype = DENSE_DTYPE if dense else OWNERSHIP_DTYPE if ownership else SAMPLE_DTYPE
        self.data = (np.empty(capacity, dtype=self.dtype) if path is None else
                     np.memmap(path, mode="w+", dtype=self.dtype, shape=(capacity,)))
        self.size = 0
        self.cursor = 0
        self.configure_sampler(surprise)

    def configure_sampler(self,surprise):
        if surprise and not self.dense:
            raise ValueError('surprise sampling requires dense replay')
        self.surprise = SurpriseSampler(self.capacity) if surprise else None
        if self.surprise and self.size:
            self.surprise.update(self.data,0,self.size)

    @property
    def nbytes(self):
        return self.data.nbytes

    def append(self, obs, mask, policy, value, turns_remaining, score_diff, has_policy, ownership=None):
        if self.dense:
            raise ValueError('dense replay requires native packed complete games')
        row = (obs, mask, policy if has_policy else 0, value, turns_remaining, score_diff, has_policy)
        if self.ownership:
            row += (ownership if ownership is not None else np.full(17, 255, dtype=np.uint8),)
        self.data[self.cursor] = row
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def append_packed(self, packed):
        rows = np.frombuffer(packed, dtype=DENSE_POOL_DTYPE if self.dense else OWNERSHIP_POOL_DTYPE if self.ownership else POOL_DTYPE)
        if self.dense:
            short, valid, opp = derive_labels(rows)
            converted = np.zeros(len(rows),dtype=self.dtype)
            for name in rows.dtype.names:
                converted[name] = rows[name]
            converted['short_target'],converted['short_valid'],converted['opp_action'] = short,valid,opp
            rows = converted
        count = len(rows)
        # Preserve ring position even if a whole chunk exceeds capacity.
        start = max(0, count - self.capacity)
        pos = (self.cursor + start) % self.capacity
        rows = rows[start:]
        first = min(len(rows), self.capacity - pos)
        self.data[pos:pos+first] = rows[:first]
        self.data[:len(rows)-first] = rows[first:]
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)
        if self.surprise is not None:
            self.surprise.update(self.data,pos,len(rows))
        return count

    def sample(self, count, rng):
        ids = self.surprise.sample(count,self.size,rng) if self.surprise is not None else rng.integers(self.size,size=count)
        return self.data[ids]

    def sample_recent(self, count, new_samples, rng):
        """Sample only the surviving rows written in the latest wave."""
        n = min(new_samples, self.size)
        offsets = rng.choice(n, size=min(count, n), replace=False)
        return self.data[(self.cursor - n + offsets) % self.capacity]
