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

    def native(self, candidates):
        return (self.c_visit, self.c_scale, self.q_norm,
                list(candidates), self.gumbel_scale)


def autocast(device, bf16):
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16) if bf16 and device.type == "cuda" else nullcontext()


def evaluate_leaf(request, model, device, bf16):
    _, rows, masks = request
    obs = np.frombuffer(rows, dtype=np.uint8).reshape(-1, OBS_SIZE).copy()
    mask = np.frombuffer(masks, dtype=np.uint8).reshape(-1, ACTION_COUNT).copy()
    with autocast(device, bf16):
        logits, values, _, _ = model(
            torch.from_numpy(obs).to(device),
            torch.from_numpy(mask).to(device),
        )
    return (logits.cpu().numpy().astype("<f4", copy=False).tobytes(),
            values.cpu().numpy().astype("<f4", copy=False).tobytes())


def unpack_results(search):
    actions, targets = search.results()
    return np.frombuffer(actions, dtype=np.uint8), np.frombuffer(targets, dtype="<f4").reshape(-1, ACTION_COUNT)


@torch.inference_mode()
def evaluate_search(search, model, device, bf16=False):
    """No per-node Python callback: one forward for each native leaf batch."""
    model.eval()
    while True:
        request = search.request()
        if not request[0]:
            break
        search.accept(*evaluate_leaf(request, model, device, bf16))
    return unpack_results(search)


def advance(search, response):
    search.accept(*response)
    return search.request()


@torch.inference_mode()
def evaluate_double_buffer(a, b, model, device, executor, bf16=False):
    """GPU owner alternates buffers; one worker advances the other native tree.

    Each SearchBatch has exactly one owner at a time. A future joins the
    previous Rust work before that batch is read or mutated again.
    """
    model.eval()
    current, other = a, b
    pending = executor.submit(other.request)
    request = current.request()
    while request[0]:
        response = evaluate_leaf(request, model, device, bf16)
        next_request = pending.result()
        if not next_request[0]:
            # The other group is done; drain the remaining group normally.
            request = advance(current, response)
            while request[0]:
                request = advance(current, evaluate_leaf(request, model, device, bf16))
            break
        pending = executor.submit(advance, current, response)
        current, other = other, current
        request = next_request
    else:
        # Initial group can also be empty; finish the outstanding group.
        request = pending.result()
        while request[0]:
            request = advance(other, evaluate_leaf(request, model, device, bf16))
    left, right = unpack_results(a), unpack_results(b)
    return (np.concatenate((left[0], right[0])),
            np.concatenate((left[1], right[1])))
