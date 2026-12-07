"""The official training driver.

Participants produce their submission with `produce_submission`; the audit
replays segments with the same `run_steps`. The driver, not the participant,
decides which pool positions each step sees and seeds torch before every step,
so a segment replayed from its starting checkpoint sees exactly the same data
and randomness as the original run.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from src.model.chessformer import Chessformer, ModelConfig

from .interface import load_module
from .pool import OfficialPool
from .spec import (ARTIFACT_DIR, CHECKPOINT_DIR, ENTRY, LOSSES, AuditConfig, Manifest, Recipe,
                   checkpoint_name, params_problems, sha256_file, to_cpu)


def calibration_view(pool: OfficialPool, max_positions: int | None):
    """What compress() receives instead of the data object: len(view), view.get(idx, device),
    view.used(). Reads are counted and capped; the underlying data is only reachable through closures,
    and the code check (challenge/sandbox.py) forbids reaching into closures, frames and object internals."""
    n = len(pool)
    used = [0]

    def get(idx, device: str = "cpu"):
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        if idx.size and (idx.min() < 0 or idx.max() >= n):
            raise IndexError("position index out of range")
        if max_positions is not None and used[0] + idx.size > max_positions:
            raise PermissionError(f"compress() may read at most {max_positions:,} positions "
                                  f"(already read {used[0]:,})")
        used[0] += int(idx.size)
        return pool.get(idx, device)

    def count() -> int:
        return used[0]

    class CalibrationView:
        __slots__ = ()

        def __len__(self) -> int:
            return n

        def get(self, idx, device: str = "cpu") -> dict:
            return get(idx, device)

        def used(self) -> int:
            return count()

    return CalibrationView()


def step_seed(seed: int, step: int) -> int:
    return (int(seed) * 1_000_003 + int(step)) % (2 ** 62)


def load_target(path: str | Path, device: str = "cpu") -> tuple[Chessformer, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Chessformer(ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck


def run_steps(trainer, pool: OfficialPool, recipe: Recipe, start: int, end: int, device: str,
              pool_seed: int | None = None) -> list[float]:
    """Steps start+1 .. end. `pool_seed` overrides the data seed (tests use it to simulate cheating)."""
    losses = []
    for step in range(start + 1, end + 1):
        torch.manual_seed(step_seed(recipe.seed, step))
        batch = pool.batch(recipe.seed if pool_seed is None else pool_seed, step, recipe.batch_size, device)
        losses.append(float(trainer.train_step(batch)))
    return losses


def produce_submission(module_path: str | Path, target_ckpt: str | Path, pool_path: str | Path,
                       recipe: Recipe, out_dir: str | Path, team: str, device: str = "cpu",
                       _cheat_pool_seed_after: int | None = None) -> Path:
    """Run compress -> fine-tune -> export and write a complete submission folder."""
    out = Path(out_dir)
    (out / CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)
    mod = load_module(module_path)
    target, ck = load_target(target_ckpt, device)
    pool = OfficialPool(pool_path)
    target_state = {k: v.clone() for k, v in ck["model"].items()}

    limits = AuditConfig()
    n_int = len(recipe.checkpoint_steps()) - 1
    if limits.max_intervals is not None and n_int > limits.max_intervals:
        raise ValueError(f"{n_int} checkpoint intervals; the audit allows at most {limits.max_intervals}: "
                         f"raise checkpoint_every")
    bad = params_problems(recipe.params)
    if bad:
        raise ValueError("; ".join(bad))
    if recipe.steps * recipe.batch_size > limits.max_positions:
        raise ValueError(f"fine-tuning budget exceeded: {recipe.steps} x {recipe.batch_size} > {limits.max_positions:,}")

    torch.manual_seed(step_seed(recipe.seed, 0))
    def warn(what: str, took: float, limit: float | None) -> None:
        if limit is not None and took > limit:
            print(f"WARNING: {what} took {took:.0f} s; the audit allows {limit:.0f} s on its machine")

    t0 = time.perf_counter()
    state = to_cpu(mod.compress(target_state, dict(ck["model_config"]), calibration_view(pool, limits.max_calib_positions),
                                recipe.seed, dict(recipe.params)))
    warn("compress()", time.perf_counter() - t0, limits.compress_seconds)
    torch.save(state, out / CHECKPOINT_DIR / checkpoint_name(0))

    t0 = time.perf_counter()
    trainer = mod.Trainer(target, state, dict(recipe.params), device)
    warn("Trainer(...)", time.perf_counter() - t0, limits.trainer_init_seconds)
    losses: dict[str, float] = {}
    marks = recipe.checkpoint_steps()
    for a, b in zip(marks[:-1], marks[1:]):
        seed_override = None
        if _cheat_pool_seed_after is not None and a >= _cheat_pool_seed_after:
            seed_override = recipe.seed + 99_991
        for i, loss in enumerate(run_steps(trainer, pool, recipe, a, b, device, seed_override)):
            losses[str(a + 1 + i)] = loss
        t0 = time.perf_counter()
        state = to_cpu(trainer.state())
        warn("state()", time.perf_counter() - t0, limits.state_seconds)
        torch.save(state, out / CHECKPOINT_DIR / checkpoint_name(b))

    art = out / ARTIFACT_DIR
    if art.exists():
        shutil.rmtree(art)
    art.mkdir()
    t0 = time.perf_counter()
    mod.export(state, art)
    warn("export()", time.perf_counter() - t0, limits.export_seconds)
    shutil.copyfile(module_path, out / ENTRY)
    (out / LOSSES).write_text(json.dumps(losses))
    Manifest(team=team, target_sha256=sha256_file(target_ckpt), pool_sha256=pool.sha256,
             recipe=recipe, entry=ENTRY).save(out)
    return out
