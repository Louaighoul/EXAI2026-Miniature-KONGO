"""Geometric Attention Bias (pooled variant), Chessformer §4.2.

Per layer:
  tokens (B,64,d) -> mean over squares (B,d)
  -> Linear(d,d2), GELU, LayerNorm            (B,d2)
  -> Linear(d2,h*d3), GELU, LayerNorm(d3)     (B,h,d3)
  -> SHARED Linear(d3,4096)                   (B,h,4096)
  -> reshape (B,h,64,64): added to QK^T/sqrt(dk) before softmax.
The final projection is one module shared by every layer (pass it in).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SharedGABTemplate(nn.Module):
    def __init__(self, d3: int):
        super().__init__()
        self.proj = nn.Linear(d3, 64 * 64)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:  # (B,h,d3) -> (B,h,64,64)
        b, h, _ = z.shape
        return self.proj(z).view(b, h, 64, 64)


class GABGenerator(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d2: int, d3: int):
        super().__init__()
        self.h, self.d3 = n_heads, d3
        self.fc1 = nn.Linear(d_model, d2)
        self.ln1 = nn.LayerNorm(d2)
        self.fc2 = nn.Linear(d2, n_heads * d3)
        self.ln2 = nn.LayerNorm(d3)

    def forward(self, x: torch.Tensor, template: SharedGABTemplate) -> torch.Tensor:
        z = x.mean(dim=1)
        z = self.ln1(F.gelu(self.fc1(z)))
        z = F.gelu(self.fc2(z)).view(x.shape[0], self.h, self.d3)
        z = self.ln2(z)
        return template(z)
