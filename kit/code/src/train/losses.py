"""Losses and metrics. Policy logits are masked to legal moves before softmax."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_log_softmax(logits: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(logits.float().masked_fill(~legal, float("-inf")), dim=-1)


def compute_losses(policy_logits, value_logits, batch, pw: float = 1.0, vw: float = 1.0):
    legal, target, wdl = batch["legal"], batch["target"], batch["wdl"]
    logp = masked_log_softmax(policy_logits, legal)
    logp_safe = logp.masked_fill(~legal, 0.0)
    policy_ce = -(target * logp_safe).sum(-1)
    ent = -(target * torch.log(target.clamp_min(1e-12))).sum(-1)
    value_ce = -(wdl * F.log_softmax(value_logits.float(), -1)).sum(-1)
    loss = pw * policy_ce.mean() + vw * value_ce.mean()
    with torch.no_grad():
        tgt = target.argmax(-1)
        top1 = (logp.argmax(-1) == tgt).float().mean()
        # top-k: target among the k most likely moves (with fewer than k legal moves, all legal
        # moves are included; the extra picks are illegal and never equal the target)
        k = min(5, logp.shape[-1])
        hit = (logp.topk(k, -1).indices == tgt[:, None])
        top3 = hit[:, :3].any(-1).float().mean()
        top5 = hit.any(-1).float().mean()
        vacc = (value_logits.argmax(-1) == wdl.argmax(-1)).float().mean()
        metrics = {
            "loss": loss.detach(),
            "policy_ce": policy_ce.mean().detach(),
            "policy_kl": (policy_ce - ent).mean().detach(),
            "value_ce": value_ce.mean().detach(),
            "policy_top1": top1,
            "policy_top3": top3,
            "policy_top5": top5,
            "value_acc": vacc,
        }
    return loss, metrics
