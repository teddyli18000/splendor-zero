"""Per-game exact observation/mask LRU with within-batch deduplication."""
from collections import OrderedDict

import numpy as np


class ObservationCache:
    def __init__(self, evaluate, cache_size=16384):
        if cache_size < 0:
            raise ValueError("negative cache size")
        self.evaluate = evaluate
        self.cache_size = cache_size
        self.clear_cache()

    def clear_cache(self):
        self.cache = OrderedDict()
        self.cache_hits = self.cache_misses = 0

    def evaluate_cached(self, obs, mask):
        if not self.cache_size:
            self.cache_misses += len(obs)
            return self.evaluate(obs, mask)
        # Exact canonical observation bytes plus the corresponding legal mask.
        # Coalesce duplicate misses within a batch before the forward pass.
        keys = [(row.tobytes(), legal.tobytes()) for row, legal in zip(obs, mask)]
        results = {}
        missing = {}
        for i, key in enumerate(keys):
            if key in self.cache:
                self.cache_hits += 1
                self.cache.move_to_end(key)
                results[key] = self.cache[key]
            elif key in missing:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
                missing[key] = i
        if missing:
            idx = list(missing.values())
            logits, value = self.evaluate(obs[idx], mask[idx])
            for key, p, v in zip(missing, logits, value):
                results[key] = (np.array(p, dtype=np.float32, copy=True),
                                np.array(v, dtype=np.float32, copy=True))
                self.cache[key] = results[key]
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        return tuple(np.stack([results[key][i] for key in keys]) for i in (0, 1))

