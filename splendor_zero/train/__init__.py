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
            torch.from_numpy(rows["obs"].copy()).to(device),
            torch.from_numpy(rows["mask"].copy()).to(device),
        )
        return float(value_ce(value, torch.from_numpy(rows["value"].copy()).to(device)))


def train_step(model, optimizer, replay, rng, device, batch_size, bf16=False,
               aux_weight=0.075, value_weight=0.5, value_smoothing=0.02,
               ownership_weight=0.075, *, rows=None):
    model.train()
    if rows is None:
        rows = replay.sample(batch_size, rng)

    def tensor(name):
        return torch.from_numpy(rows[name].copy()).to(device)

    optimizer.zero_grad(set_to_none=True)
    with autocast(device, bf16):
        obs = tensor("obs")
        use_ownership = model.config.arch_version == 3 and replay.ownership
        output = model(obs, tensor("mask"), ownership=True) if use_ownership else model(obs, tensor("mask"))
        logits, value, turns, margin = output[:4]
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
        own_loss = loss.new_zeros(())
        if use_ownership:
            labels = tensor("ownership").long()
            def entity_loss(logits, target):
                return F.cross_entropy(logits.flatten(0,1), target.flatten(),
                                       ignore_index=255, reduction="sum")
            own_loss = (entity_loss(output[4], labels[:, :12]) +
                        entity_loss(output[5], labels[:, 12:])) / (labels != 255).sum().clamp_min(1)
            loss = loss + ownership_weight * own_loss
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return {key: float(x.detach()) for key, x in dict(
        loss=loss, policy=policy_loss, value=hard_ce,
        policy_kl=policy_loss.detach() - target_entropy,
        tempo=tempo_loss, margin=margin_loss, ownership=own_loss, grad_norm=grad_norm).items()}
