"""Validity audit of a submission.

Checks, in order:
  manifest      manifest valid; target and fine-tuning set hashes are the official ones; participant
                module within the code-size cap and passing the import and code rules
                (challenge/sandbox.py); fine-tuning budget (steps x batch) and number of checkpoint
                intervals within the caps; every required checkpoint present
  compression   re-running `compress` (on a budgeted, timed view of the data) reproduces the submitted
                initial checkpoint: float tensors within a relative tolerance, everything else exactly
  trajectory    every checkpoint has the same structure (keys, types, dtypes, shapes); no interval moves
                the whole state, or any single tensor, far more per step than its median interval
  segments      the FIRST and the LAST checkpoint intervals plus a few others chosen at random with the organisers'
                secret seed are replayed from their starting checkpoint with the official driver. The
                replay must land on the submitted end checkpoint as a whole AND tensor by tensor, match
                every non-float entry exactly, reproduce the logged losses, stay within the compute and
                time limits, and BEHAVE like the submitted checkpoint: both are exported, decoded in the
                sandbox and compared on positions drawn with the audit seed
  final_link    exporting the last checkpoint gives the submitted artifact
The audit never produces a score; a failure flags the submission for review.
Participant code never runs in the audit process: compress / Trainer / export run in a guarded worker
process that cannot read the submission folder (challenge/worker.py), and decode() runs in the decoder
sandbox (challenge/sandbox.py). Still deploy the audit in a container without network or secret data.
"""
from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from src.model.chessformer import Chessformer, ModelConfig

from .sandbox import artifact_problems, decode_sandboxed, review_flags, static_check
from .spec import (ARTIFACT_DIR, CHECKPOINT_DIR, LOSSES, AuditConfig, Manifest, ManifestError,
                   checkpoint_name, flatten_tensors, sha256_file)
from .worker import run_job

MIN_TORCH = (2, 6)   # torch.load(weights_only=True) had a code-execution flaw before 2.6 (CVE-2025-32434)


def _torch_ok() -> bool:
    try:
        return tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= MIN_TORCH
    except ValueError:
        return False

PLAIN = (bool, int, float, str, type(None))


def _check(name: str, passed: bool, **details) -> dict:
    return {"check": name, "passed": bool(passed), **details}


# ----------------------------------------------------------------------------------------- state helpers
def leaves(obj, prefix: str = "") -> dict:
    """Every leaf of a state by path: tensors and plain values. Raises on any other type."""
    out = {}
    if torch.is_tensor(obj) or isinstance(obj, PLAIN):
        out[prefix] = obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if not isinstance(k, (str, int)):
                raise TypeError(f"state key {k!r} at '{prefix}' is not a string or integer")
            out.update(leaves(v, f"{prefix}/{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(leaves(v, f"{prefix}/{i}" if prefix else str(i)))
    else:
        raise TypeError(f"state entry '{prefix}' has type {type(obj).__name__}; only tensors, numbers, "
                        f"strings, booleans, None, lists, tuples and dicts are allowed")
    return out


def structure(obj) -> dict:
    """path -> (kind, dtype, shape): what must stay constant from checkpoint to checkpoint."""
    return {k: ("tensor", str(v.dtype), tuple(v.shape)) if torch.is_tensor(v) else (type(v).__name__,)
            for k, v in leaves(obj).items()}


def state_distance(a: dict, b: dict) -> tuple[float, list[str]]:
    """L2 distance over all float tensors of two states; also returns mismatching keys/shapes."""
    fa, fb = flatten_tensors(a), flatten_tensors(b)
    bad = sorted(set(fa) ^ set(fb)) + [k for k in fa if k in fb and fa[k].shape != fb[k].shape]
    sq = sum(float(((fa[k] - fb[k]) ** 2).sum()) for k in fa if k in fb and fa[k].shape == fb[k].shape)
    return math.sqrt(sq), bad


def relative_tensor_errors(a: dict, b: dict) -> tuple[float, list[str]]:
    """Largest per-tensor relative L2 error between two states, and mismatching keys."""
    fa, fb = flatten_tensors(a), flatten_tensors(b)
    bad = sorted(set(fa) ^ set(fb)) + [k for k in fa if k in fb and fa[k].shape != fb[k].shape]
    worst = 0.0
    for k in fa:
        if k in fb and fa[k].shape == fb[k].shape:
            denom = max(float(fb[k].norm()), 1e-12)
            worst = max(worst, float((fa[k] - fb[k]).norm()) / denom)
    return worst, bad


def exact_mismatches(a: dict, b: dict) -> list[str]:
    """Non-float entries (integer/bool tensors, numbers, strings) that differ; structure differences too."""
    la, lb = leaves(a), leaves(b)
    bad = sorted(set(la) ^ set(lb))
    for k in la:
        if k not in lb:
            continue
        x, y = la[k], lb[k]
        if torch.is_tensor(x) != torch.is_tensor(y):
            bad.append(k)
        elif torch.is_tensor(x):
            if x.dtype != y.dtype or x.shape != y.shape:
                bad.append(k)
            elif not x.is_floating_point() and not torch.equal(x.cpu(), y.cpu()):
                bad.append(k)
        elif isinstance(x, float) and isinstance(y, float):
            if not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-12):
                bad.append(k)
        elif type(x) is not type(y) or x != y:
            bad.append(k)
    return bad


def per_tensor_segment_ratio(start: dict, replay: dict, end: dict) -> tuple[float, str | None]:
    """Worst, over float tensors, of |replay - end| / |end - start| (how far the replay misses, relative to
    how far that tensor moved). A tensor that moved less than 1e-6 of its norm counts as not moved."""
    fs, fr, fe = flatten_tensors(start), flatten_tensors(replay), flatten_tensors(end)
    worst, key = 0.0, None
    for k, e in fe.items():
        if k not in fr or k not in fs or fr[k].shape != e.shape or fs[k].shape != e.shape:
            return math.inf, k
        miss = float((fr[k] - e).norm())
        if miss == 0.0:
            continue
        moved = max(float((e - fs[k]).norm()), 1e-6 * float(e.norm()), 1e-12)
        r = miss / moved if math.isfinite(miss) and math.isfinite(moved) else math.inf
        if r > worst:
            worst, key = r, k
    return worst, key


def _load(path: Path):
    # weights_only: a checkpoint may hold tensors, numbers, strings, lists and dicts, never code
    return torch.load(path, map_location="cpu", weights_only=True)


def choose_segments(recipe, audit_seed: int, n_segments: int) -> list[int]:
    """Indices of the checkpoint intervals replayed: always the last one (it produces the scored
    checkpoint) and the first one (the per-tensor trajectory check skips it, see trajectory_check), plus
    `n_segments` others drawn from the organisers' secret audit seed."""
    n_seg = len(recipe.checkpoint_steps()) - 1
    if n_seg <= 0:
        return []
    middle = list(range(1, n_seg - 1))
    rng = np.random.default_rng([int(audit_seed), int(recipe.seed)])
    others = rng.choice(middle, size=min(n_segments, len(middle)), replace=False).tolist() if middle else []
    return sorted(set(others) | {0, n_seg - 1})


# ---------------------------------------------------------------------------------------- trajectory
def trajectory_check(sub: Path, marks: list[int], max_ratio: float | None, max_tensor_ratio: float | None) -> dict:
    """Reads every checkpoint once. Structure must stay constant; per step, no interval may move the whole
    state more than `max_ratio` x the median interval, nor any single float tensor more than
    `max_tensor_ratio` x its own median interval. The per-tensor test skips the first interval: optimiser
    statistics start from zero and fill up there (58x on an honest run, 20x without it); the first
    interval is always replayed instead (choose_segments)."""
    prev = _load(sub / CHECKPOINT_DIR / checkpoint_name(marks[0]))
    struct0 = structure(prev)
    rates: list[float] = []
    t_rates: dict[str, list[float]] = {}
    for a, b in zip(marks[:-1], marks[1:]):
        cur = _load(sub / CHECKPOINT_DIR / checkpoint_name(b))
        s = structure(cur)
        if s != struct0:
            diff = sorted(k for k in set(s) | set(struct0) if s.get(k) != struct0.get(k))
            return _check("trajectory", False, error=f"checkpoint {b} changes the state structure: {diff[:5]}")
        fa, fb = flatten_tensors(prev), flatten_tensors(cur)
        steps = max(b - a, 1)
        sq = 0.0
        for k in fb:
            d = float((fb[k] - fa[k]).norm())
            if not math.isfinite(d):
                return _check("trajectory", False, error=f"checkpoint {b}: {k} holds NaN or infinite values")
            sq += d * d
            t_rates.setdefault(k, []).append(d / steps)
        # integer and boolean tensors (codes, masks): share of elements that changed, per step
        la, lb = leaves(prev), leaves(cur)
        for k, x in lb.items():
            if torch.is_tensor(x) and not x.is_floating_point() and x.numel():
                t_rates.setdefault("int:" + k, []).append(float((x != la[k]).float().mean()) / steps)
        rates.append(math.sqrt(sq) / steps)
        prev = cur
    if len(rates) < 3:
        return _check("trajectory", True, note="fewer than 3 intervals")

    def spike(r: list[float]) -> tuple[float, int]:
        med, i = float(np.median(r)), int(np.argmax(r))
        return (r[i] / med if med > 0 else (0.0 if r[i] == 0 else math.inf)), i

    ratio, wi = spike(rates)
    t_ratio, t_key, t_i = 0.0, None, 0
    for k, r in t_rates.items():
        if len(r) < 4:
            continue
        x, i = spike(r[1:])
        if x > t_ratio:
            t_ratio, t_key, t_i = x, k, i + 1
    ok = (max_ratio is None or ratio <= max_ratio) and (max_tensor_ratio is None or t_ratio <= max_tensor_ratio)
    return _check("trajectory", ok, max_ratio=ratio, limit=max_ratio,
                  worst_interval=f"{marks[wi]}->{marks[wi + 1]}",
                  max_tensor_ratio=t_ratio, tensor_limit=max_tensor_ratio, worst_tensor=t_key,
                  worst_tensor_interval=f"{marks[t_i]}->{marks[t_i + 1]}")


# ----------------------------------------------------------------------------------------- behaviour
class _Behaviour:
    """Positions for the behaviour check, drawn once with the audit seed, and decoded-model comparison."""

    def __init__(self, path: str | Path, n: int, audit_seed: int, target_config: dict, device: str):
        from .scorer import _csr_mask  # local: scorer imports the sandbox, like this module
        d = np.load(path)
        total = len(d["planes"])
        rows = np.sort(np.random.default_rng([int(audit_seed), 911]).choice(total, size=min(n, total), replace=False))
        off, idx = d["legal_off"], d["legal_idx"]
        cnt = off[rows + 1] - off[rows]
        sub_off = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
        sub_idx = np.concatenate([idx[off[r]:off[r + 1]] for r in rows]).astype(np.int64)
        self.planes, self.aux, self.elo = d["planes"][rows], d["aux"][rows], np.asarray(d["elo"][rows], np.float32)
        self.mask = _csr_mask(sub_off, sub_idx, np.arange(len(rows)))
        self.n, self.target_config, self.device = len(rows), dict(target_config), device

    def top_moves(self, entry: Path, artifact: Path, cfg: AuditConfig) -> np.ndarray:
        from .scorer import _forward
        mcfg, sd = decode_sandboxed(entry, artifact, timeout=cfg.decode_seconds)
        if dict(mcfg) != self.target_config:
            raise ValueError("decoded configuration differs from the target's")
        model = Chessformer(ModelConfig.from_dict(mcfg))
        model.load_state_dict({k: v.float() for k, v in sd.items()})
        model = model.to(self.device).eval()
        lp = _forward(model, self.planes, self.aux, self.elo, self.mask, self.device)
        return lp.argmax(-1).numpy()


def _over(limit: float | None, value: float) -> bool:
    return limit is not None and value > limit


STARTUP_SECONDS = 180.0   # worker start-up (Python, torch, model, data) on top of each call's own limit


TIMING_SLACK = 1.3       # the wall clock (measured outside the worker) may exceed the reported time by this
TIMING_EXTRA = 90.0      # ... plus this many seconds (module import, saving the result)


def _timing_ok(reported: float, wall: float) -> bool:
    return wall <= TIMING_SLACK * reported + TIMING_EXTRA


def _export(entry: Path, state_path: Path, recipe: dict, device: str, cfg: AuditConfig, dest: Path) -> float:
    res = run_job("export", entry, recipe, device, (cfg.export_seconds or 600.0) * 1.5 + STARTUP_SECONDS,
                  state_in=state_path, keep_artifact_to=dest)
    if not _timing_ok(float(res["seconds"]), float(res["wall_seconds"])):
        raise ValueError(f"export: reported {res['seconds']:.0f} s but took {res['wall_seconds']:.0f} s")
    return float(res["seconds"])


# ---------------------------------------------------------------------------------------------- audit
def run_audit(sub_dir: str | Path, target_ckpt: str | Path, pool_path: str | Path,
              cfg: AuditConfig | None = None, audit_seed: int = 0, device: str = "cpu",
              segments: list[int] | None = None, behaviour_path: str | Path | None = None,
              decoded_reference: str | Path | None = None, all_segments: bool = False,
              stop_early: bool = False) -> dict:
    """`segments`: explicit segment indices to replay (tests); default = first + last + random choice.
    `behaviour_path`: positions for the behaviour check (any .npz with planes, aux, elo, legal_off,
    legal_idx). Official audits pass a set the teams have never seen; default: the fine-tuning set.
    Participant code never runs in this process: every compress / Trainer / export call runs in a guarded
    worker process that cannot read the submission folder (challenge/worker.py).
    `decoded_reference`: the decoded weights stored when the entry was scored (organisers); the final link
    then also checks that decode gives the same weights now as it did for scoring.
    `all_segments`: replay every interval (for the top entries). `stop_early`: stop at the first failed check."""
    if not _torch_ok():
        raise RuntimeError(f"the audit needs torch >= {MIN_TORCH[0]}.{MIN_TORCH[1]} (found {torch.__version__})")
    cfg = cfg or AuditConfig()
    sub = Path(sub_dir)
    checks: list[dict] = []
    report = {"submission": str(sub), "checks": checks}

    # --- manifest and files
    try:
        man = Manifest.load(sub)
    except ManifestError as e:
        checks.append(_check("manifest", False, error=str(e)))
        report["passed"] = False
        return report
    report["team"] = man.team
    problems = []
    if man.target_sha256 != sha256_file(target_ckpt):
        problems.append("target checkpoint hash is not the official one")
    if man.pool_sha256 != sha256_file(pool_path):
        problems.append("fine-tuning set hash is not the official one")
    entry = sub / man.entry
    if not entry.is_file():
        problems.append(f"missing {man.entry}")
    elif entry.stat().st_size > cfg.max_code_bytes:
        problems.append(f"{man.entry} is {entry.stat().st_size} bytes (cap {cfg.max_code_bytes})")
    else:
        problems += [f"{man.entry}: {p}" for p in static_check(entry)]  # imports, dynamic exec, introspection
        report["review_flags"] = review_flags(entry)
    budget = man.recipe.steps * man.recipe.batch_size
    if budget > cfg.max_positions:
        problems.append(f"fine-tuning budget exceeded: {man.recipe.steps} steps x {man.recipe.batch_size} = "
                        f"{budget:,} positions (cap {cfg.max_positions:,})")
    marks = man.recipe.checkpoint_steps()
    if cfg.max_intervals is not None and len(marks) - 1 > cfg.max_intervals:
        problems.append(f"{len(marks) - 1} checkpoint intervals (cap {cfg.max_intervals})")
    missing = [s for s in marks if not (sub / CHECKPOINT_DIR / checkpoint_name(s)).is_file()]
    if missing:
        problems.append(f"missing checkpoints for steps {missing[:5]}{'...' if len(missing) > 5 else ''}")
    problems += artifact_problems(sub / ARTIFACT_DIR)
    checks.append(_check("manifest", not problems, problems=problems))
    if problems:
        report["passed"] = False
        return report

    ck = torch.load(target_ckpt, map_location="cpu", weights_only=True)
    target_config = dict(ck["model_config"])
    del ck
    recipe = man.recipe
    rec = {"seed": recipe.seed, "batch_size": recipe.batch_size, "steps": recipe.steps,
           "checkpoint_every": recipe.checkpoint_every, "params": dict(recipe.params)}
    exports: list[float] = []   # every export() call, timed in its worker

    # --- compression replay
    try:
        res = run_job("compress", entry, rec, device, (cfg.compress_seconds or 600.0) + STARTUP_SECONDS,
                      target=target_ckpt, pool=pool_path, max_calib=cfg.max_calib_positions)
        mine, took = res["state"], float(res["seconds"])
        if not _timing_ok(took, float(res["wall_seconds"])):
            raise ValueError(f"compress: reported {took:.0f} s but took {res['wall_seconds']:.0f} s")
        theirs = _load(sub / CHECKPOINT_DIR / checkpoint_name(0))
        err, bad = relative_tensor_errors(mine, theirs)
        exact = exact_mismatches(mine, theirs)
        checks.append(_check("compression", not bad and not exact and err <= cfg.compression_rel_tol
                             and not _over(cfg.compress_seconds, took),
                             max_relative_error=err, tolerance=cfg.compression_rel_tol, mismatched=(bad + exact)[:10],
                             seconds=took, time_limit=cfg.compress_seconds, positions_read=res["positions_read"]))
    except Exception as e:  # noqa: BLE001
        checks.append(_check("compression", False, error=repr(e)))

    # --- trajectory (no GPU: reads every checkpoint once)
    try:
        checks.append(trajectory_check(sub, marks, cfg.max_step_ratio, cfg.max_tensor_step_ratio))
    except Exception as e:  # noqa: BLE001
        checks.append(_check("trajectory", False, error=repr(e)))

    # --- segment replays
    if stop_early and not all(c["passed"] for c in checks):
        report["passed"] = False
        report["stopped_early"] = True
        return report
    if segments is None:
        segments = (list(range(len(marks) - 1)) if all_segments
                    else choose_segments(recipe, audit_seed, cfg.n_segments))
    logged = json.loads((sub / LOSSES).read_text()) if (sub / LOSSES).is_file() else {}
    behaviour = None
    if segments and cfg.behaviour_positions:
        try:
            behaviour = _Behaviour(behaviour_path or pool_path, cfg.behaviour_positions, audit_seed,
                                   target_config, device)
        except Exception as e:  # noqa: BLE001
            checks.append(_check("behaviour_set", False, error=repr(e)))
    per_1k_limit = cfg.max_seconds_per_1k_positions or 10.0
    for si in segments:
        a, b = marks[si], marks[si + 1]
        try:
            start_path = sub / CHECKPOINT_DIR / checkpoint_name(a)
            end_path = sub / CHECKPOINT_DIR / checkpoint_name(b)
            positions = (b - a) * recipe.batch_size
            timeout = (1.5 * per_1k_limit * positions / 1000 + (cfg.trainer_init_seconds or 120.0) * 2
                       + (cfg.state_seconds or 60.0) + STARTUP_SECONDS)
            res = run_job("segment", entry, rec, device, timeout, target=target_ckpt, pool=pool_path,
                          state_in=start_path, a=a, b=b)
            # the expected end checkpoint is read only now, after the worker has exited
            start, end = _load(start_path), _load(end_path)
            replay, losses = res["state"], res["losses"]
            per_1k = float(res["train_seconds"]) / max(positions / 1000, 1e-9)
            init_s, state_s = float(res["init_seconds"]), float(res["state_seconds"])
            reported = init_s + float(res["train_seconds"]) + state_s
            # the worker also ran one untimed warm-up step with its own Trainer
            timing_ok = _timing_ok(reported + init_s + reported / max(b - a, 1), float(res["wall_seconds"]))
            foreign = int(res.get("foreign_rows", 0))

            dist, bad = state_distance(replay, end)
            moved, _ = state_distance(start, end)
            ratio = dist / moved if moved > 0 else (0.0 if dist == 0 else math.inf)
            t_ratio, t_key = per_tensor_segment_ratio(start, replay, end)
            exact = exact_mismatches(replay, end)
            loss_gap = max((abs(losses[i] - logged[str(a + 1 + i)]) / max(abs(logged[str(a + 1 + i)]), 1e-8)
                            for i in range(len(losses)) if str(a + 1 + i) in logged), default=None)
            gap_bad = cfg.max_loss_gap is not None and (loss_gap is None or loss_gap > cfg.max_loss_gap)
            finite = all(isinstance(x, (int, float)) and math.isfinite(x) for x in losses) and \
                all(math.isfinite(float(logged.get(str(a + 1 + i), 0.0))) for i in range(len(losses)))
            gap_bad = gap_bad or not finite or (loss_gap is not None and not math.isfinite(loss_gap))
            diff = None
            if behaviour is not None:
                with tempfile.TemporaryDirectory(prefix="behaviour_") as tmp:
                    tmp = Path(tmp)
                    torch.save(replay, tmp / "replay.pt")
                    exports.append(_export(entry, tmp / "replay.pt", rec, device, cfg, tmp / "replay_art"))
                    exports.append(_export(entry, end_path, rec, device, cfg, tmp / "end_art"))
                    top_r = behaviour.top_moves(entry, tmp / "replay_art", cfg)
                    top_e = behaviour.top_moves(entry, tmp / "end_art", cfg)
                diff = float((top_r != top_e).mean())
            ok = (not bad and not exact and ratio <= cfg.segment_tol and not gap_bad and timing_ok and foreign == 0
                  and not _over(cfg.max_tensor_segment_ratio, t_ratio)
                  and not _over(cfg.max_seconds_per_1k_positions, per_1k)
                  and not _over(cfg.trainer_init_seconds, init_s) and not _over(cfg.state_seconds, state_s)
                  and (behaviour is None or (diff is not None and not _over(cfg.max_behaviour_diff, diff))))
            checks.append(_check(f"segment {a}->{b}", ok,
                                 distance_ratio=ratio, tolerance=cfg.segment_tol, distance=dist, moved=moved,
                                 max_tensor_ratio=t_ratio, tensor_tolerance=cfg.max_tensor_segment_ratio,
                                 worst_tensor=t_key, exact_mismatches=exact[:10],
                                 behaviour_diff=diff, behaviour_limit=cfg.max_behaviour_diff,
                                 behaviour_positions=behaviour.n if behaviour is not None else 0,
                                 max_relative_loss_gap=loss_gap, loss_gap_limit=cfg.max_loss_gap, mismatched=bad[:10],
                                 seconds_per_1k_positions=per_1k, compute_limit=cfg.max_seconds_per_1k_positions,
                                 trainer_init_seconds=init_s, state_seconds=state_s,
                                 wall_seconds=float(res["wall_seconds"]), timing_consistent=timing_ok,
                                 foreign_positions=foreign, forwarded_positions=int(res.get("forwarded_rows", 0))))
        except Exception as e:  # noqa: BLE001
            checks.append(_check(f"segment {a}->{b}", False, error=repr(e)))
        if stop_early and not checks[-1]["passed"]:
            report["passed"] = False
            report["stopped_early"] = True
            return report

    # --- final link: artifact == export(last checkpoint)
    try:
        with tempfile.TemporaryDirectory(prefix="final_link_") as tmp:
            art = Path(tmp) / "artifact"
            exports.append(_export(entry, sub / CHECKPOINT_DIR / checkpoint_name(marks[-1]), rec, device, cfg, art))
            cfg_a, sd_a = decode_sandboxed(entry, art, timeout=cfg.decode_seconds)
        cfg_b, sd_b = decode_sandboxed(entry, sub / ARTIFACT_DIR, timeout=cfg.decode_seconds)
        pairs = [(cfg_a, sd_a, cfg_b, sd_b)]
        if decoded_reference is not None:      # what was decoded (and scored) when the entry arrived
            ref = torch.load(decoded_reference, map_location="cpu", weights_only=True)
            pairs.append((cfg_b, sd_b, ref["config"], ref["state_dict"]))
        same_cfg, worst, bad = True, 0.0, []
        for c1, s1, c2, s2 in pairs:
            same_cfg = same_cfg and dict(c1) == dict(c2)
            bad += sorted(set(s1) ^ set(s2))
            for k in s1:
                if k in s2:
                    if s1[k].shape != s2[k].shape:
                        bad.append(k)
                    elif s1[k].numel():
                        d = float((s1[k].float() - s2[k].float()).abs().max())
                        worst = max(worst, d if math.isfinite(d) else math.inf)
        slow_export = max(exports) if exports else 0.0
        checks.append(_check("final_link", same_cfg and not bad and worst <= cfg.final_abs_tol
                             and not _over(cfg.export_seconds, slow_export),
                             max_abs_difference=worst, tolerance=cfg.final_abs_tol, same_config=same_cfg,
                             mismatched=bad[:10], slowest_export_seconds=slow_export,
                             export_time_limit=cfg.export_seconds))
    except Exception as e:  # noqa: BLE001
        checks.append(_check("final_link", False, error=repr(e)))

    report["passed"] = all(c["passed"] for c in checks)
    return report
