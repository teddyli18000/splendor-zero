"""Single-owner batched network evaluation of Rust search requests."""

from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch

from splendor_zero.engine import OBS_SIZE, ACTION_COUNT


@dataclass(frozen=True)
class SearchConfig:
    c_visit: float = 50.0
    c_scale: float = 0.5
    q_norm: str = "none"
    max_considered_fast: int = 8
    max_considered_full: int = 16
    gumbel_scale: float = 1.0
    crn: bool = False
    candidate_cap: int | None = None

    def __post_init__(self):
        if self.candidate_cap is not None and self.candidate_cap < 1:
            raise ValueError("candidate_cap must be positive")

    def native(self, candidates):
        return (self.c_visit, self.c_scale, self.q_norm,
                list(candidates), self.gumbel_scale)

    def candidates_for(self, mode, count=1):
        if self.candidate_cap is not None:
            cap = self.candidate_cap
        elif mode == "gumbel":
            cap = self.max_considered_full
        else:
            cap = ACTION_COUNT
        return [cap] * count


def autocast(device, bf16):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if bf16 and device.type == "cuda" else nullcontext()


class LeafEvaluator:
    """Reusable writable host staging and one combined D2H transfer.

    The optional compiled function closes over the original module; training
    and checkpointing continue to use that module, never the wrapper.
    """
    def __init__(self, model, device, bf16, capacity, static=False, compile=False):
        self.model, self.device, self.bf16 = model, device, bf16
        self.capacity, self.static = capacity, static or compile
        self.eval_rows = self.requests = 0
        self.padded_rows = 0
        self.profile = dict(evaluator_seconds=0.)
        pinned = device.type == "cuda"
        self.obs = torch.empty((capacity, OBS_SIZE), dtype=torch.uint8, pin_memory=pinned)
        self.mask = torch.empty((capacity, ACTION_COUNT), dtype=torch.uint8, pin_memory=pinned)

        def forward(obs, mask):
            logits, values, _, _ = model(obs, mask)
            return torch.cat((logits.float(), values.float()), dim=-1)

        self.forward = torch.compile(forward, mode="reduce-overhead", dynamic=False) if compile else forward

    @torch.inference_mode()
    def __call__(self, request):
        started = perf_counter()
        indices, rows, masks = request
        n = len(indices)
        if not 0 < n <= self.capacity:
            raise ValueError("leaf request exceeds staging capacity")
        size = self.capacity if self.static else n
        obs = self.obs.numpy()
        mask = self.mask.numpy()
        np.copyto(obs[:n], np.frombuffer(rows, dtype=np.uint8).reshape(n, OBS_SIZE))
        np.copyto(mask[:n], np.frombuffer(masks, dtype=np.uint8).reshape(n, ACTION_COUNT))
        if size > n:
            obs[n:size] = obs[0]
            mask[n:size] = mask[0]
        with autocast(self.device, self.bf16):
            output = self.forward(
                self.obs[:size].to(self.device, non_blocking=True),
                self.mask[:size].to(self.device, non_blocking=True),
            )
        # Blocking D2H also ensures staging is safe to reuse next call.
        result = output[:n].cpu().numpy().astype("<f4", copy=False)
        self.eval_rows += n
        self.requests += 1
        self.padded_rows += size - n
        self.profile['evaluator_seconds'] += perf_counter()-started
        return result[:, :ACTION_COUNT].tobytes(), result[:, ACTION_COUNT:].tobytes()


def evaluate_leaf(request, model, device, bf16):
    return LeafEvaluator(model, device, bf16, len(request[0]))(request)


def unpack_results(search):
    actions, targets = search.results()
    return np.frombuffer(actions, dtype=np.uint8), np.frombuffer(targets, dtype="<f4").reshape(-1, ACTION_COUNT)


@torch.inference_mode()
def evaluate_search(search, model, device, bf16=False, evaluator=None):
    """No per-node Python callback: one forward for each native leaf batch."""
    model.eval()
    while True:
        request = search.request()
        if not request[0]:
            break
        if evaluator is None:
            evaluator = LeafEvaluator(model, device, bf16, len(request[0]))
        search.accept(*evaluator(request))
    return unpack_results(search)


def advance(search, response):
    search.accept(*response)
    return search.request()


@torch.inference_mode()
def evaluate_double_buffer(a, b, model, device, executor, bf16=False, evaluator=None):
    """GPU owner alternates buffers; one worker advances the other native tree.

    Each SearchBatch has exactly one owner at a time. A future joins the
    previous Rust work before that batch is read or mutated again.
    """
    model.eval()
    current, other = a, b
    pending = executor.submit(other.request)
    request = current.request()
    if evaluator is None:
        evaluator = LeafEvaluator(model, device, bf16, max(len(request[0]), 1))
        # The other group can be larger for direct callers; normal split uses A>=B.
        initial = pending.result()
        if len(initial[0]) > evaluator.capacity:
            evaluator = LeafEvaluator(model, device, bf16, len(initial[0]))
    while request[0]:
        response = evaluator(request)
        next_request = pending.result()
        if not next_request[0]:
            # The other group is done; drain the remaining group normally.
            request = advance(current, response)
            while request[0]:
                request = advance(current, evaluator(request))
            break
        pending = executor.submit(advance, current, response)
        current, other = other, current
        request = next_request
    else:
        # Initial group can also be empty; finish the outstanding group.
        request = pending.result()
        while request[0]:
            request = advance(other, evaluator(request))
    left, right = unpack_results(a), unpack_results(b)
    return (np.concatenate((left[0], right[0])),
            np.concatenate((left[1], right[1])))


class StaticLeafBuffer:
    """One pool's host/device buffers. CUDA owner alone calls this object.

    Responses become immutable Python bytes only after D2H completion.
    The host and device storage can then be safely reused.
    """
    def __init__(self, model, device, bf16, capacity, compile=False):
        self.device, self.bf16, self.capacity = device, bf16, capacity
        self.eval_rows = self.requests = self.padded_rows = 0
        self.profile = dict(evaluator_seconds=0., h2d_seconds=0.,
                            forward_seconds=0., d2h_seconds=0., graph_setup_seconds=0.)
        self.cuda = device.type == "cuda"
        self.capture = compile and self.cuda
        self.obs = torch.empty((capacity, OBS_SIZE), dtype=torch.uint8, pin_memory=self.cuda)
        self.mask = torch.empty((capacity, ACTION_COUNT), dtype=torch.uint8, pin_memory=self.cuda)
        self.out = torch.empty((capacity, ACTION_COUNT+4), dtype=torch.float32, pin_memory=self.cuda)
        self.dev_obs = torch.empty_like(self.obs, device=device)
        self.dev_mask = torch.empty_like(self.mask, device=device)
        self.graph = None
        if self.cuda:
            self.stream = torch.cuda.Stream(device=device)
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

        def forward(obs, mask):
            logits, values, _, _ = model(obs, mask)
            return torch.cat((logits.float(), values.float()), dim=-1)

        # Explicit graphs own fixed storage. Do not nest Inductor's automatic
        # reduce-overhead CUDA graphs inside an explicit capture.
        self.forward = torch.compile(forward, dynamic=False) if self.capture else forward

    def _capture(self):
        started = perf_counter()
        # Warm up compilation and allocator on the capture stream with valid rows.
        # Casts must be captured, not cached across warmup and graph capture:
        # the underlying FP32 actor weights change in-place at wave barriers.
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16,
                            cache_enabled=False):
            for _ in range(3):
                self.forward(self.dev_obs, self.dev_mask)
            self.stream.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.dev_out = self.forward(self.dev_obs, self.dev_mask)
        self.stream.synchronize()
        self.profile["graph_setup_seconds"] += perf_counter()-started

    @torch.inference_mode()
    def __call__(self, request):
        started = perf_counter()
        ids, rows, masks = request
        n = len(ids)
        if not 0 < n <= self.capacity:
            raise ValueError("leaf request exceeds static buffer capacity")
        np.copyto(self.obs[:n].numpy(), np.frombuffer(rows, np.uint8).reshape(n, OBS_SIZE))
        np.copyto(self.mask[:n].numpy(), np.frombuffer(masks, np.uint8).reshape(n, ACTION_COUNT))
        if self.cuda:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                a,b,c,d = self.events
                a.record()
                self.dev_obs[:n].copy_(self.obs[:n], non_blocking=True)
                self.dev_mask[:n].copy_(self.mask[:n], non_blocking=True)
                # Only valid bytes cross PCIe; pad with a valid position on device.
                if n < self.capacity:
                    self.dev_obs[n:].copy_(self.dev_obs[:1].expand(self.capacity-n,-1))
                    self.dev_mask[n:].copy_(self.dev_mask[:1].expand(self.capacity-n,-1))
                b.record()
                if self.capture:
                    if self.graph is None:
                        b.synchronize()
                        transfer_seconds = a.elapsed_time(b)/1000
                        self._capture()
                        # Setup is reported separately, not as steady-state forward.
                        a.record()
                        b.record()
                        self.profile['h2d_seconds'] += transfer_seconds
                    self.graph.replay()
                    output = self.dev_out
                else:
                    with autocast(self.device, self.bf16):
                        output = self.forward(self.dev_obs, self.dev_mask)
                c.record()
                self.out[:n].copy_(output[:n], non_blocking=True)
                d.record()
            d.synchronize()
            self.profile["h2d_seconds"] += a.elapsed_time(b)/1000
            self.profile["forward_seconds"] += b.elapsed_time(c)/1000
            self.profile["d2h_seconds"] += c.elapsed_time(d)/1000
            self.padded_rows += self.capacity-n
        else:
            started_forward = perf_counter()
            output = self.forward(self.obs[:n], self.mask[:n])
            self.out[:n].copy_(output)
            self.profile["forward_seconds"] += perf_counter()-started_forward
        self.requests += 1
        self.eval_rows += n
        result = self.out[:n].numpy()
        response = result[:, :ACTION_COUNT].astype("<f4",copy=False).tobytes(), result[:, ACTION_COUNT:].astype("<f4",copy=False).tobytes()
        self.profile["evaluator_seconds"] += perf_counter()-started
        return response


class PipelineEvaluator:
    def __init__(self, model, device, bf16, capacity, compile=False, pools=2):
        self.buffers = [StaticLeafBuffer(model, device, bf16, capacity, compile) for _ in range(pools)]

    def for_pool(self, i):
        return self.buffers[i]

    @property
    def eval_rows(self):
        return sum(b.eval_rows for b in self.buffers)

    @property
    def requests(self):
        return sum(b.requests for b in self.buffers)

    @property
    def padded_rows(self):
        return sum(b.padded_rows for b in self.buffers)

    @property
    def profile(self):
        return {k: sum(b.profile[k] for b in self.buffers) for k in self.buffers[0].profile}
