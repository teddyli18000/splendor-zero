"""Replay read budget and optional optimizer-step LR schedule."""

from dataclasses import dataclass
from math import cos, pi

import torch


@dataclass
class ReplayBudget:
    ratio: float = 2.0
    warmup_games: int = 256
    completed: int = 0
    credit: float = 0.0

    def updates(self, games, new_samples, batch_size):
        self.completed += games
        if self.completed < self.warmup_games or new_samples == 0:
            return 0
        # No catch-up debt for waves before warmup; only current new writes.
        self.credit += self.ratio * new_samples
        count = int(self.credit // batch_size)
        self.credit -= count * batch_size
        return count


def lr_scheduler(optimizer, warmup_steps=0, cosine_steps=0):
    """Linear warmup then cosine decay to zero, indexed by optimizer steps."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if not cosine_steps:
            return 1.0
        progress = min(1.0, (step - warmup_steps) / cosine_steps)
        return 0.5 * (1 + cos(pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
