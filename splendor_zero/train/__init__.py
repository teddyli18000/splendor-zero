"""Phased self-play and optimizer updates."""

import numpy as np
import torch
from torch.nn import functional as F

from splendor_zero.search import autocast


def smooth_value(target, players, epsilon):
    live = torch.arange(target.shape[-1], device=target.device) < players[:, None]
    return (1 - epsilon) * target + epsilon * live.float() / players[:, None]


def value_ce(value, target):
    return -(target * value.clamp_min(1e-8).log()).sum(-1).mean()


@torch.inference_mode()
def fresh_value_ce(model, replay, new_samples, rng, device, bf16=False, count=256):
    if not new_samples:
        return None
    rows = replay.sample_recent(count, new_samples, rng)
    model.eval()
    with autocast(device, bf16):
        _, value, _, _ = model(
            torch.from_numpy(np.ascontiguousarray(rows["obs"])).to(device),
            torch.from_numpy(np.ascontiguousarray(rows["mask"])).to(device),
        )
        return float(value_ce(value, torch.from_numpy(np.ascontiguousarray(rows["value"])).to(device)))


def train_step(model, optimizer, replay, rng, device, batch_size, bf16=False,
               aux_weight=0.075, value_weight=0.25, value_smoothing=0.05):
    model.train()
    rows = replay.sample(batch_size, rng)

    def tensor(name):
        return torch.from_numpy(np.ascontiguousarray(rows[name])).to(device)

    optimizer.zero_grad(set_to_none=True)
    with autocast(device, bf16):
        obs = tensor("obs")
        logits, value, turns, margin = model(obs, tensor("mask"))
        target = tensor("policy").float()
        target = target / target.sum(-1, keepdim=True).clamp_min(1e-8)
        flags = tensor("has_policy").float()
        policy_loss = (-(target * logits.log_softmax(-1)).sum(-1) * flags).sum() / flags.sum().clamp_min(1)
        target_entropy = (-(target * target.clamp_min(1e-8).log()).sum(-1) * flags).sum() / flags.sum().clamp_min(1)
        hard_value = tensor("value")
        value_loss = value_ce(value, smooth_value(hard_value, obs[:, 0].float(), value_smoothing))
        hard_ce = value_ce(value.detach(), hard_value)
        tempo_loss = F.smooth_l1_loss(turns / 100, tensor("turns_remaining") / 100)
        margin_loss = F.smooth_l1_loss(margin / 15, tensor("score_diff") / 15)
        loss = policy_loss + value_weight * value_loss + aux_weight * (tempo_loss + margin_loss)
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return {key: float(x.detach()) for key, x in dict(
        loss=loss, policy=policy_loss, value=hard_ce,
        policy_kl=policy_loss.detach() - target_entropy,
        tempo=tempo_loss, margin=margin_loss, grad_norm=grad_norm).items()}
