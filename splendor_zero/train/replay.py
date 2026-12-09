"""Fixed-width ring storage, allocated once; no Python objects per sample."""

import numpy as np

from splendor_zero.engine import OBS_SIZE, ACTION_COUNT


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


class Replay:
    def __init__(self, capacity, path=None, ownership=False):
        if capacity <= 0:
            raise ValueError("positive replay capacity required")
        self.capacity = capacity
        self.ownership = ownership
        self.dtype = OWNERSHIP_DTYPE if ownership else SAMPLE_DTYPE
        self.data = (np.empty(capacity, dtype=self.dtype) if path is None else
                     np.memmap(path, mode="w+", dtype=self.dtype, shape=(capacity,)))
        self.size = 0
        self.cursor = 0

    @property
    def nbytes(self):
        return self.data.nbytes

    def append(self, obs, mask, policy, value, turns_remaining, score_diff, has_policy, ownership=None):
        row = (obs, mask, policy if has_policy else 0, value, turns_remaining, score_diff, has_policy)
        if self.ownership:
            row += (ownership if ownership is not None else np.full(17, 255, dtype=np.uint8),)
        self.data[self.cursor] = row
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def append_packed(self, packed):
        rows = np.frombuffer(packed, dtype=OWNERSHIP_POOL_DTYPE if self.ownership else POOL_DTYPE)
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
        return count

    def sample(self, count, rng):
        return self.data[rng.integers(self.size, size=count)]

    def sample_recent(self, count, new_samples, rng):
        """Sample only the surviving rows written in the latest wave."""
        n = min(new_samples, self.size)
        offsets = rng.choice(n, size=min(count, n), replace=False)
        return self.data[(self.cursor - n + offsets) % self.capacity]
