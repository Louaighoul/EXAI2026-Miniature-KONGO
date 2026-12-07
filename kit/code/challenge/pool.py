"""The official fine-tuning data (the "pool") and its deterministic batch sampler.

In this edition the pool is the official fine-tuning set, data/miniature_finetune_set.npz: 10,000 positions from
real Lichess games. Every participant fine-tunes on it only. Batch `step` of a run with seed `seed` is a
pure function of (seed, step), so any segment of a run can be replayed from its starting checkpoint
without replaying earlier steps.

File format (.npz, uncompressed):
  planes    uint8   [N,104,8]   history bitboards (side-to-move frame)
  aux       uint8   [N,8]
  elo       float32 [N,2]       normalised (side to move, opponent)
  legal_off int64   [N+1]       CSR offsets into legal_idx
  legal_idx uint16  [M]         legal moves, policy index
optional (present in the fine-tuning set; passed to the Trainer in every batch):
  played    int16   [N]         the move the human played (policy index)
  result    int8    [N]         game result for the side to move: +1 win, 0 draw, -1 loss
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.data.movemap import POLICY_SIZE

from .spec import sha256_file


def dense_to_csr(legal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.nonzero(legal)
    off = np.zeros(len(legal) + 1, np.int64)
    np.add.at(off, rows + 1, 1)
    return np.cumsum(off), cols.astype(np.uint16)


def save_pool(path: str | Path, planes, aux, elo, legal) -> str:
    """legal: dense bool [N,POLICY_SIZE] or a (off, idx) CSR pair. Returns the file's sha256."""
    if isinstance(legal, tuple):
        off, idx = legal
    else:
        off, idx = dense_to_csr(np.asarray(legal, bool))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f, planes=np.asarray(planes, np.uint8), aux=np.asarray(aux, np.uint8),
                 elo=np.asarray(elo, np.float32), legal_off=np.asarray(off, np.int64),
                 legal_idx=np.asarray(idx, np.uint16))
    return sha256_file(path)


def batch_indices(n: int, seed: int, step: int, batch_size: int) -> np.ndarray:
    """Positions used at `step` of a run with `seed`: independent of every other step."""
    rng = np.random.default_rng([int(seed), int(step)])
    return np.sort(rng.choice(n, size=min(batch_size, n), replace=False))


class OfficialPool:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        d = np.load(self.path)
        self.planes, self.aux, self.elo = d["planes"], d["aux"], d["elo"]
        self.legal_off, self.legal_idx = d["legal_off"], d["legal_idx"]
        self.played = d["played"].astype(np.int64) if "played" in d.files else None
        self.result = d["result"].astype(np.float32) if "result" in d.files else None
        self.sha256 = sha256_file(self.path)

    def __len__(self) -> int:
        return len(self.planes)

    def get(self, idx: np.ndarray, device: str = "cpu") -> dict[str, torch.Tensor]:
        idx = np.asarray(idx)
        legal = torch.zeros(len(idx), POLICY_SIZE, dtype=torch.bool)
        for j, i in enumerate(idx):
            legal[j, torch.from_numpy(self.legal_idx[self.legal_off[i]:self.legal_off[i + 1]].astype(np.int64))] = True
        out = {"planes": torch.from_numpy(self.planes[idx]).to(device),
               "aux": torch.from_numpy(self.aux[idx]).to(device),
               "elo": torch.from_numpy(self.elo[idx]).to(device),
               "legal": legal.to(device)}
        if self.played is not None:
            out["played"] = torch.from_numpy(self.played[idx]).to(device)
        if self.result is not None:
            out["result"] = torch.from_numpy(self.result[idx]).to(device)
        return out

    def batch(self, seed: int, step: int, batch_size: int, device: str = "cpu") -> dict[str, torch.Tensor]:
        return self.get(batch_indices(len(self), seed, step, batch_size), device)


def build_pool_from_selfplay(model, out: str | Path, n_positions: int, seed: int = 0, device: str = "cuda",
                             games_per_round: int = 512, max_plies: int = 140) -> str:
    """Organiser tool: generate the official pool from the target model playing itself. Returns the sha256."""
    from src.compress.selfplay import selfplay_positions
    parts, n, r = [], 0, 0
    while n < n_positions:
        p = selfplay_positions(model, n_games=games_per_round, max_plies=max_plies,
                               temperature=[0.7, 1.0, 1.3][r % 3], device=device, seed=seed * 1000 + r)
        parts.append({k: v.numpy() for k, v in p.items()})
        n += len(p["planes"])
        r += 1
    cat = {k: np.concatenate([p[k] for p in parts])[:n_positions] for k in parts[0]}
    return save_pool(out, cat["planes"], cat["aux"], cat["elo"], cat["legal"])
