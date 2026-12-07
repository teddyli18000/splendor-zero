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


@torch.inference_mode()
def evaluate_search(search, model, device, bf16=False):
    """No per-node Python callback: one forward for each native leaf batch."""
    model.eval()
    while True:
        indices, rows, masks = search.request()
        if not indices:
            break
        obs = np.frombuffer(rows, dtype=np.uint8).reshape(-1, OBS_SIZE).copy()
        mask = np.frombuffer(masks, dtype=np.uint8).reshape(-1, ACTION_COUNT).copy()
        with autocast(device, bf16):
            logits, values, _, _ = model(
                torch.from_numpy(obs).to(device),
                torch.from_numpy(mask).to(device),
            )
        search.accept(
            logits.cpu().numpy().astype("<f4", copy=False).tobytes(),
            values.cpu().numpy().astype("<f4", copy=False).tobytes(),
        )
    actions, targets = search.results()
    return np.frombuffer(actions, dtype=np.uint8), np.frombuffer(targets, dtype="<f4").reshape(-1, ACTION_COUNT)
