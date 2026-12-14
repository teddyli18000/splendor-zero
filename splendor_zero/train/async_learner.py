"""Bounded single-owner learner; actor sees a frozen wave snapshot."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter

import torch

from splendor_zero.train import train_step


class AsyncLearner:
    """The collector owns the ring and RNG; only copied rows reach the worker.

    Compute credit from ordered admission prefixes, with the original wave
    warmup rule: if the wave reaches warmup, its earlier rows earn credit too.
    The ReplayBudget itself is committed exactly once after the wave.
    """
    def __init__(self, model, optimizer, scheduler, ema, replay, rng, device,
                 budget, batch_size, bf16, **loss_options):
        self.model, self.optimizer, self.scheduler, self.ema = model, optimizer, scheduler, ema
        self.replay, self.rng, self.device = replay, rng, device
        self.budget, self.batch_size, self.bf16 = budget, batch_size, bf16
        self.loss_options = loss_options
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="learner")
        self.pending = deque()
        self.metrics = []
        self.issued = 0
        self.seconds = 0.
        self.wait_seconds = 0.
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        if self.stream is not None:
            self.stream.wait_stream(torch.cuda.current_stream(device))

    def _step(self, rows):
        started = perf_counter()
        with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
            metrics = train_step(self.model, self.optimizer, self.replay, None,
                                 self.device, self.batch_size, self.bf16, rows=rows,
                                 **self.loss_options)
            if self.ema is not None:
                self.ema.update()
            self.scheduler.step()
            if self.stream is not None:
                self.stream.synchronize()
        return metrics, perf_counter()-started

    def _join_one(self):
        started = perf_counter()
        metrics, seconds = self.pending.popleft().result()
        self.wait_seconds += perf_counter()-started
        self.metrics.append(metrics)
        self.seconds += seconds

    def admit(self, completed, samples):
        if self.budget.completed + completed < self.budget.warmup_games:
            return
        target = int((self.budget.credit + self.budget.ratio * samples) // self.batch_size)
        while self.issued < target:
            # At most two copied batches (one running, one queued). No learner
            # thread can ever sample from or hold a view into the mutable ring.
            if len(self.pending) == 2:
                self._join_one()
            rows = self.replay.sample(self.batch_size, self.rng)
            self.pending.append(self.executor.submit(self._step, rows))
            self.issued += 1

    def finish(self):
        while self.pending:
            self._join_one()
        return self.metrics

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.executor.shutdown(wait=True, cancel_futures=True)
