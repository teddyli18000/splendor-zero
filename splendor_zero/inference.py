"""Observation-only, soft-deadline root-parallel PUCT deployment agent."""
from collections import OrderedDict
from time import perf_counter

import numpy as np

from splendor_zero import _engine
from splendor_zero.engine import OBS_SIZE, ACTION_COUNT


class SplendorAgent:
    """One instance per game, call reset() at a new game.

    choose() accepts the current canonical 494-byte ActorObservation and
    optional native legal mask. Main/Discard/Noble share one absolute deadline.
    Backend calls are synchronous and cannot be preempted by Python; the
    safety margin and measured batch latency prevent most overruns, not a
    hard real-time guarantee. Warm up before serving.
    """
    def __init__(self, evaluate, *, seconds=5.0, safety=0.05, trees=8,
                 sims_per_tree=2048, seed=42, clock=perf_counter, crn=False,
                 endgame=True, cache_size=16384, early_stop=True, c_scale=0.5, q_norm='none'):
        if not 0 < seconds <= 3600 or not 0 <= safety < seconds or trees < 1 or sims_per_tree < 1 or cache_size < 0:
            raise ValueError("invalid inference budget")
        self.evaluate = evaluate
        self.seconds, self.safety = seconds, safety
        self.trees, self.sims_per_tree = trees, sims_per_tree
        self.rng = np.random.default_rng(seed)
        self.clock = clock
        self.crn, self.endgame, self.early_stop = crn, endgame, early_stop
        if not np.isfinite(c_scale) or c_scale < 0 or q_norm not in ('none', 'minmax'):
            raise ValueError('invalid PUCT tuning')
        self.search_options = (50.0, c_scale, q_norm, [16] * trees, 0.0)
        self.cache_size = cache_size
        self.batch_seconds = 0.0
        self.reset()

    @classmethod
    def from_checkpoint(cls, path, *, device="cpu", bf16=False, **kwargs):
        import torch
        from splendor_zero.nn.onnx_runtime import load_checkpoint
        from splendor_zero.search import autocast

        device = torch.device(device)
        if bf16 and device.type != "cuda":
            raise ValueError("BF16 requires CUDA")
        model = load_checkpoint(path, device)

        @torch.inference_mode()
        def evaluate(obs, mask):
            with autocast(device, bf16):
                logits, value, _, _ = model(torch.from_numpy(obs.copy()).to(device),
                                           torch.from_numpy(mask.copy()).to(device))
            output = torch.cat((logits.float(), value.float()), -1).cpu().numpy()
            return output[:, :ACTION_COUNT], output[:, ACTION_COUNT:]

        return cls(evaluate, **kwargs)

    @classmethod
    def from_onnx(cls, path, *, provider="CPUExecutionProvider", threads=1, **kwargs):
        from splendor_zero.nn.onnx_runtime import OnnxRuntime
        return cls(OnnxRuntime(path, provider, threads), **kwargs)

    def reset(self):
        self.turn = None
        self.deadline = None
        self.last = None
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

    def warmup(self, obs, mask):
        """Run a real legal batch outside the serving deadline."""
        row = np.frombuffer(bytes(obs), dtype=np.uint8).reshape(1, OBS_SIZE)
        legal = np.frombuffer(bytes(mask), dtype=np.uint8).reshape(1, ACTION_COUNT)
        start = self.clock()
        self.evaluate(np.repeat(row, self.trees, 0), np.repeat(legal, self.trees, 0))
        self.batch_seconds = self.clock() - start

    def choose(self, obs, mask=None, *, deadline=None):
        start = self.clock()
        row = bytes(obs)
        native_mask = np.frombuffer(bytes(_engine.observation_mask(row)), dtype=np.uint8)
        if mask is not None and bytes(mask) != native_mask.tobytes():
            raise ValueError("legal mask disagrees with canonical observation")
        legal = np.flatnonzero(native_mask)
        key = (int.from_bytes(row[4:8], "little"), row[1])
        phase = row[2]
        if key != self.turn:
            self.turn = key
            self.deadline = start + self.seconds
        if deadline is not None:
            self.deadline = min(self.deadline, deadline)
        # Main reserves 10% for possible follow-ups; Discard reserves 4%
        # for Noble. All phases share the same absolute end-of-turn time.
        reserve = self.seconds * (0.10 if phase == 0 else 0.04 if phase == 1 else 0.0)
        stop = self.deadline - self.safety - reserve
        seed = int(self.rng.integers(0, 2**64, dtype=np.uint64))
        action = int(legal[0]) if len(legal) == 1 else int(_engine.observation_baseline(row, seed))
        simulations = batches = 0
        reason = 'fallback' if len(legal) > 1 else 'single_legal'
        proven = (_engine.observation_endgame(row) if self.endgame and len(legal) > 1
                  and self.clock() < stop else None)
        if proven is not None:
            action, reason = proven, 'proven_win'
        elif len(legal) > 1 and self.clock() + self.batch_seconds < stop:
            seeds = [int(x) for x in self.rng.integers(0, 2**64, self.trees, dtype=np.uint64)]
            search = _engine.observation_search(row, [self.sims_per_tree] * self.trees, seeds, self.crn, self.search_options)
            reason = 'search'
            while self.clock() + self.batch_seconds < stop:
                tick = self.clock()
                indices, rows, masks = search.request(max(0.0, stop - tick - self.batch_seconds))
                if not indices:
                    break
                if self.clock() + self.batch_seconds >= stop:
                    break  # pending leaf is not a completed simulation
                x = np.frombuffer(rows, dtype=np.uint8).reshape(-1, OBS_SIZE)
                m = np.frombuffer(masks, dtype=np.uint8).reshape(-1, ACTION_COUNT)
                logits, value = self.evaluate_cached(x, m)
                search.accept(np.asarray(logits, dtype="<f4").tobytes(),
                              np.asarray(value, dtype="<f4").tobytes())
                batches += 1
                self.batch_seconds = max(self.batch_seconds * 0.95, self.clock() - tick)
                if self.early_stop and search.partial_choice(True) is not None:
                    reason = 'locked_visits'
                    break
            partial = search.partial_choice()
            if partial is not None:
                action, simulations = partial
        if not native_mask[action]:
            raise RuntimeError("search returned illegal action")
        end = self.clock()
        self.last = dict(action=action, simulations=simulations, batches=batches,
                         phase=phase, seconds=end-start, remaining=self.deadline-end,
                         overrun=end > self.deadline, reason=reason,
                         cache_hits=self.cache_hits, cache_misses=self.cache_misses,
                         cache_hit_rate=self.cache_hits / max(1, self.cache_hits + self.cache_misses))
        return action
