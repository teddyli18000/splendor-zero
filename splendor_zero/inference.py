"""Observation-only, soft-deadline root-parallel PUCT deployment agent."""
from time import perf_counter

import numpy as np

from splendor_zero import _engine
from splendor_zero.cache import ObservationCache
from splendor_zero.engine import OBS_SIZE, ACTION_COUNT


class SplendorAgent(ObservationCache):
    """One instance per game, call reset() at a new game.

    choose() accepts the current canonical 494-byte ActorObservation and
    optional native legal mask. Main/Discard/Noble share one absolute deadline.
    Backend calls are synchronous and cannot be preempted by Python; the
    safety margin and measured batch latency prevent most overruns, not a
    hard real-time guarantee. Warm up before serving.
    """
    def __init__(self, evaluate, *, seconds=5.0, safety=0.05, trees=8,
                 sims_per_tree=2048, seed=42, clock=perf_counter, crn=False,
                 endgame=True, cache_size=16384, early_stop=True, c_scale=0.5, q_norm='none',
                 search='puct', wave_batch_size=16, gumbel_scale=0.0, candidate_cap=None):
        if not 0 < seconds <= 3600 or not 0 <= safety < seconds or trees < 1 or sims_per_tree < 1 or cache_size < 0:
            raise ValueError("invalid inference budget")
        super().__init__(evaluate, cache_size)
        if search not in ('puct', 'gumbel', 'bifv') or wave_batch_size < 1 or not np.isfinite(gumbel_scale) or gumbel_scale < 0:
            raise ValueError('invalid search mode or wave configuration')
        if candidate_cap is not None and candidate_cap < 1:
            raise ValueError('invalid candidate cap')
        self.search_mode, self.wave_batch_size = search, wave_batch_size
        self.candidate_cap = candidate_cap
        self.seconds, self.safety = seconds, safety
        self.trees, self.sims_per_tree = trees, sims_per_tree
        self.rng = np.random.default_rng(seed)
        self.clock = clock
        self.crn, self.endgame, self.early_stop = crn, endgame, early_stop
        if not np.isfinite(c_scale) or c_scale < 0 or q_norm not in ('none', 'minmax'):
            raise ValueError('invalid search tuning')
        cap = candidate_cap if candidate_cap is not None else (16 if search == 'gumbel' else ACTION_COUNT)
        self.search_options = (50.0, c_scale, q_norm, [cap] * (1 if search == 'gumbel' else trees), gumbel_scale)
        if search == 'gumbel' and trees * sims_per_tree > 2**32-1:
            raise ValueError('Gumbel simulation cap exceeds u32')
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
        self.dag_hits = 0
        self.dag_lookups = 0
        self.clear_cache()

    def warmup(self, obs, mask):
        """Run a real legal batch outside the serving deadline."""
        row = np.frombuffer(bytes(obs), dtype=np.uint8).reshape(1, OBS_SIZE)
        legal = np.frombuffer(bytes(mask), dtype=np.uint8).reshape(1, ACTION_COUNT)
        start = self.clock()
        if self.search_mode == 'gumbel':
            cap = self.candidate_cap if self.candidate_cap is not None else 16
            width = min(self.wave_batch_size, cap)
        else:
            width = self.trees
        self.evaluate(np.repeat(row, width, 0), np.repeat(legal, width, 0))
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
        dag_hits = dag_lookups = 0
        reason = 'fallback' if len(legal) > 1 else 'single_legal'
        proven = (_engine.observation_endgame(row) if self.endgame and len(legal) > 1
                  and self.clock() < stop else None)
        if proven is not None:
            action, reason = proven, 'proven_win'
        elif len(legal) > 1 and self.clock() + self.batch_seconds < stop:
            if self.search_mode == 'gumbel':
                search = _engine.observation_wave_search(row, self.sims_per_tree * self.trees, seed,
                                                        self.crn, self.search_options, self.wave_batch_size)
            else:
                seeds = [int(x) for x in self.rng.integers(0, 2**64, self.trees, dtype=np.uint64)]
                search = _engine.observation_search(row, [self.sims_per_tree] * self.trees, seeds,
                                                    self.crn, self.search_options, self.search_mode)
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
                if self.search_mode == 'puct' and self.early_stop and search.partial_choice(True) is not None:
                    reason = 'locked_visits'
                    break
            partial = search.partial_choice()
            if partial is not None:
                action, simulations = partial
            dag_hits, dag_lookups = search.dag_stats()
            self.dag_hits += dag_hits
            self.dag_lookups += dag_lookups
        if not native_mask[action]:
            raise RuntimeError("search returned illegal action")
        end = self.clock()
        self.last = dict(action=action, simulations=simulations, batches=batches,
                         phase=phase, seconds=end-start, remaining=self.deadline-end,
                         overrun=end > self.deadline, reason=reason,
                         cache_hits=self.cache_hits, cache_misses=self.cache_misses,
                         cache_hit_rate=self.cache_hits / max(1, self.cache_hits + self.cache_misses),
                         dag_hits=dag_hits, dag_lookups=dag_lookups,
                         dag_hit_rate=dag_hits / max(1, dag_lookups))
        return action
