"""Chessformer: pre-norm encoder over 64 square tokens with GAB.

No CLS token, no causal mask, no absolute position embedding: GAB supplies
all positional information. Every layer is identically shaped.

Input: decoded shard tensors (planes [B,104,8] uint8 bitboard bytes,
aux [B,8] uint8) are unpacked ON THE GPU into (B,64,110) features:
  104 history planes + 4 castling + 1 en-passant square + 1 rule50/100.
Versus lc0's classic 112: the two constant planes are dropped (runbook), and
the side-to-move plane is swapped for an explicit en-passant square, since
the board is already in the side-to-move frame. 110 channels total.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gab import GABGenerator, SharedGABTemplate
from .heads import PolicyHead, ValueHead

IN_CHANNELS = 110
ELO_CENTRE, ELO_SCALE = 2000.0, 400.0  # same rating normalisation as the dataset builders


@dataclass
class ModelConfig:
    d_model: int = 320
    n_layers: int = 8
    mlp_dim: int = 640
    n_heads: int = 10
    gab_d2: int = 64
    gab_d3: int = 48
    value_hidden: int = 128
    in_channels: int = IN_CHANNELS
    elo_inputs: int = 0  # 2 = condition on (side-to-move Elo, opponent Elo), normalised

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> dict:
        return asdict(self)


_SHIFTS = torch.arange(8, dtype=torch.uint8)


def normalise_elo(elo) -> torch.Tensor:
    return (torch.as_tensor(elo, dtype=torch.float32) - ELO_CENTRE) / ELO_SCALE


def unpack_inputs(planes: torch.Tensor, aux: torch.Tensor, elo: torch.Tensor | None = None) -> torch.Tensor:
    """planes (B,104,8) uint8, aux (B,8) uint8 [, elo (B,k) normalised] -> (B,64,110+k) float."""
    b = planes.shape[0]
    bits = (planes.unsqueeze(-1) >> _SHIFTS.to(planes.device)) & 1  # (B,104,rank,file)
    x = bits.view(b, 104, 64).transpose(1, 2).float()
    auxf = aux.float()
    castle = auxf[:, 0:4].unsqueeze(1).expand(b, 64, 4)
    ep = torch.zeros(b, 64, 1, device=planes.device)
    epfile = ((aux[:, 4:5] >> _SHIFTS.to(planes.device)) & 1).float()  # (B,8)
    ep[:, 40:48, 0] = epfile  # en-passant target square on rank 6 (index 5)
    r50 = (auxf[:, 5:6] / 100.0).unsqueeze(1).expand(b, 64, 1)
    parts = [x, castle, ep, r50]
    if elo is not None:
        parts.append(elo.float().unsqueeze(1).expand(b, 64, elo.shape[1]))
    return torch.cat(parts, dim=2)


class Block(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        self.h = c.n_heads
        self.dh = c.d_model // c.n_heads
        self.ln1 = nn.LayerNorm(c.d_model)
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model)
        self.out = nn.Linear(c.d_model, c.d_model)
        self.gab = GABGenerator(c.d_model, c.n_heads, c.gab_d2, c.gab_d3)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.fc1 = nn.Linear(c.d_model, c.mlp_dim)
        self.fc2 = nn.Linear(c.mlp_dim, c.d_model)

    def forward(self, x: torch.Tensor, template: SharedGABTemplate) -> torch.Tensor:
        b, n, d = x.shape
        y = self.ln1(x)
        bias = self.gab(y, template).to(y.dtype)  # (B,h,64,64) additive, pre-softmax
        q, k, v = self.qkv(y).view(b, n, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.out(a.transpose(1, 2).reshape(b, n, d))
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x


class Chessformer(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        assert c.d_model % c.n_heads == 0
        self.cfg = c
        self.embed = nn.Linear(c.in_channels + c.elo_inputs, c.d_model)
        self.template = SharedGABTemplate(c.gab_d3)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layers))
        self.ln_f = nn.LayerNorm(c.d_model)
        self.policy = PolicyHead(c.d_model)
        self.value = ValueHead(c.d_model, c.value_hidden)
        self.apply(self._init)
        for blk in self.blocks:  # scale residual projections for depth
            nn.init.normal_(blk.out.weight, std=0.02 / (2 * c.n_layers) ** 0.5)
            nn.init.normal_(blk.fc2.weight, std=0.02 / (2 * c.n_layers) ** 0.5)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear) and m.out_features != 4096:
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        for blk in self.blocks:
            x = blk(x, self.template)
        return self.ln_f(x)

    def forward(self, planes: torch.Tensor, aux: torch.Tensor,
                elo: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """elo: (B,2) normalised (side to move, opponent); required iff cfg.elo_inputs."""
        if self.cfg.elo_inputs:
            if elo is None:
                raise ValueError("this model is rating-conditioned: pass elo")
            h = self.forward_features(unpack_inputs(planes, aux, elo))
        else:
            h = self.forward_features(unpack_inputs(planes, aux))
        return self.policy(h), self.value(h)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def param_breakdown(model: Chessformer) -> dict[str, int]:
    out: dict[str, int] = {}
    for name, p in model.named_parameters():
        if name.startswith("blocks."):
            part = name.split(".")[2]
            key = {"qkv": "attention", "out": "attention", "fc1": "mlp", "fc2": "mlp",
                   "gab": "gab_generator", "ln1": "layernorm", "ln2": "layernorm"}[part]
        else:
            key = name.split(".")[0]
        out[key] = out.get(key, 0) + p.numel()
    return out
