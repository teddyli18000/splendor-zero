"""Replay read budget and optional optimizer-step LR schedule."""

from dataclasses import dataclass
from math import cos, pi

import torch


@dataclass
class ReplayBudget:
    ratio: float = 1.0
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


def lr_scheduler(optimizer, warmup_steps=0, cosine_steps=0, min_lr_ratio=0.1):
    """Linear warmup then cosine decay to a nonzero floor, indexed by optimizer steps."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        if not cosine_steps:
            return 1.0
        progress = min(1.0, (step - warmup_steps) / cosine_steps)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + cos(pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def restore_scheduler(scheduler, state):
    """Reapply the current schedule at the saved step, including M3 migration."""
    scheduler.load_state_dict(state)
    rates = [base * factor(scheduler.last_epoch)
             for base, factor in zip(scheduler.base_lrs, scheduler.lr_lambdas)]
    for group, rate in zip(scheduler.optimizer.param_groups, rates):
        group["lr"] = rate
    scheduler._last_lr = rates
