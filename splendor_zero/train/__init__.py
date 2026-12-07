"""Phased self-play and optimizer updates."""

import numpy as np
import torch
from torch.nn import functional as F

from splendor_zero.search import autocast


def train_step(model, optimizer, replay, rng, device, batch_size, bf16=False,
               aux_weight=0.075):
    model.train()
    rows = replay.sample(batch_size, rng)

    def tensor(name):
        return torch.from_numpy(np.ascontiguousarray(rows[name])).to(device)

    optimizer.zero_grad(set_to_none=True)
    with autocast(device, bf16):
        logits, value, turns, margin = model(tensor("obs"), tensor("mask"))
        target = tensor("policy").float()
        target = target / target.sum(-1, keepdim=True).clamp_min(1e-8)
        flags = tensor("has_policy").float()
        policy_loss = (-(target * logits.log_softmax(-1)).sum(-1) * flags).sum() / flags.sum().clamp_min(1)
        value_loss = -(tensor("value") * value.clamp_min(1e-8).log()).sum(-1).mean()
        tempo_loss = F.smooth_l1_loss(turns / 100, tensor("turns_remaining") / 100)
        margin_loss = F.smooth_l1_loss(margin / 15, tensor("score_diff") / 15)
        loss = policy_loss + value_loss + aux_weight * (tempo_loss + margin_loss)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return {key: float(x.detach()) for key, x in dict(
        loss=loss, policy=policy_loss, value=value_loss,
        tempo=tempo_loss, margin=margin_loss, grad_norm=grad_norm).items()}
