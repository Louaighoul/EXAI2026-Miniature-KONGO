"""Policy (from-to + promotion bias) and value (WDL) heads."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.movemap import POLICY_SIZE, PROMO_BASE


def _promo_gather() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For the 96 promo slots: flat from-to index, destination file, piece."""
    ft, tf_, pc = [], [], []
    for k in range(POLICY_SIZE - PROMO_BASE):
        piece, j = k % 4, k // 4
        ff, dlt = j // 3, j % 3
        tf = min(max(ff + dlt - 1, 0), 7)  # invalid slots clamp; legality mask removes them
        ft.append((48 + ff) * 64 + 56 + tf)
        tf_.append(tf)
        pc.append(piece)
    return torch.tensor(ft), torch.tensor(tf_), torch.tensor(pc)


class PolicyHead(nn.Module):
    """logits[from,to] = q_from . k_to / sqrt(d); promotions add a per-piece
    bias computed from the destination (last-rank) key."""

    def __init__(self, d_model: int):
        super().__init__()
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.promo = nn.Linear(d_model, 4)
        self.scale = 1.0 / math.sqrt(d_model)
        ft, tf, pc = _promo_gather()
        self.register_buffer("promo_ft", ft, persistent=False)
        self.register_buffer("promo_tf", tf, persistent=False)
        self.register_buffer("promo_pc", pc, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,64,d) -> (B,4192)
        q, k = self.q(x), self.k(x)
        ft = torch.matmul(q, k.transpose(1, 2)).mul(self.scale).flatten(1)  # (B,4096)
        pbias = self.promo(k[:, 56:64])  # (B,8 files,4 pieces)
        promo = ft[:, self.promo_ft] + pbias[:, self.promo_tf, self.promo_pc]
        return torch.cat([ft, promo], dim=1)


class ValueHead(nn.Module):
    def __init__(self, d_model: int, hidden: int = 128):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, hidden)
        self.fc2 = nn.Linear(hidden, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B,64,d) -> (B,3) W/D/L logits
        return self.fc2(F.relu(self.fc1(self.ln(x.mean(dim=1)))))
