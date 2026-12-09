"""Single-owner batched network evaluation of Rust search requests."""

from contextlib import nullcontext
from dataclasses import dataclass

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

    def native(self, candidates):
        return (self.c_visit, self.c_scale, self.q_norm,
                list(candidates), self.gumbel_scale)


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
        pinned = device.type == "cuda"
        self.obs = torch.empty((capacity, OBS_SIZE), dtype=torch.uint8, pin_memory=pinned)
        self.mask = torch.empty((capacity, ACTION_COUNT), dtype=torch.uint8, pin_memory=pinned)

        def forward(obs, mask):
            logits, values, _, _ = model(obs, mask)
            return torch.cat((logits.float(), values.float()), dim=-1)

        self.forward = torch.compile(forward, mode="reduce-overhead", dynamic=False) if compile else forward

    @torch.inference_mode()
    def __call__(self, request):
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
