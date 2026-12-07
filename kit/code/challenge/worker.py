"""Audit worker: runs the participant's compress / Trainer / export in a separate, guarded process.

Why: in the audit, these calls must not be able to see the answer. If they ran inside the audit process,
or could read the submission folder, a Trainer could load the NEXT checkpoint from disk and return it as
its "replay", read losses.json, or an export could copy the submitted artifact; every replay check would
then pass whatever the run really was. So each call runs in a fresh process that:
  * sees a private folder holding only a copy of submission.py; its input state arrives already loaded;
  * may read the official code, the official model and fine-tuning set, and the Python installation;
  * may write only its private output folder;
  * cannot open the network, start processes, use ctypes, or patch the official classes (challenge/guard.py);
  * is killed when it exceeds its time limit.
The audit process then reads the outputs with torch.load(weights_only=True) and compares them itself.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import torch

from .guard import os_sandbox, resource_limits
from .sandbox import ALLOWED_IMPORTS, ALLOWED_OFFICIAL, REPO

_RUNNER = r'''
import json, os, sys, time
job = json.load(open(sys.argv[1]))
repo, out, device = job["repo"], job["out"], job["device"]
sys.path.insert(0, repo)
import numpy as np, torch
import torch.nn, torch.nn.functional                    # noqa: E401
import src.model.chessformer, src.train.losses, src.data.movemap  # noqa: E401
import importlib.util
from pathlib import Path
from challenge.driver import calibration_view, load_target, run_steps, step_seed
from challenge.interface import load_module
from challenge.pool import OfficialPool
from challenge.spec import Recipe, to_cpu
from challenge.guard import install, system_read_roots

def sync():
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()

mode = job["mode"]
recipe = Recipe(**job["recipe"])
params = dict(recipe.params)
need_model = mode in ("compress", "segment")
target, ck = load_target(job["target"], device) if need_model else (None, None)
pool = OfficialPool(job["pool"]) if need_model else None
state_in = torch.load(job["state_in"], map_location="cpu", weights_only=True) if job.get("state_in") else None
state_warm = torch.load(job["state_in"], map_location="cpu", weights_only=True) if mode == "segment" else None
if target is not None:                                  # device context and kernels, before the guard
    with torch.no_grad():
        b = pool.get(np.arange(min(8, len(pool))), device)
        target(b["planes"], b["aux"], b["elo"])
    sync()
foreign = {"rows": 0, "forwarded": 0}
if mode == "segment":
    # Rule R2: the target may only be run on positions of the fine-tuning set (ratings and history planes may
    # be changed, the current position, planes 0-11, may not). Count the rows that are not pool positions.
    known = {bytes(r) for r in np.ascontiguousarray(pool.planes[:, :12, :]).reshape(len(pool), -1)}
    def _check_rows(module, args):
        x = args[0].detach()
        if x.dtype != torch.uint8:
            x = x.round().clamp(0, 255).to(torch.uint8)
        rows = x[:, :12, :].reshape(x.shape[0], -1).cpu().numpy()
        foreign["forwarded"] += len(rows)
        foreign["rows"] += sum(1 for r in rows if r.tobytes() not in known)
    target.register_forward_pre_hook(_check_rows)
print("READY", flush=True)                              # the parent starts its own clock here
_null = os.open(os.devnull, os.O_WRONLY)                # participant output goes nowhere (and the parent's
os.dup2(_null, 1)                                       # pipe closes, so it cannot fill the parent's memory)
install(read_roots=[job["module_dir"], out] + system_read_roots(repo) + job.get("extra_read", []),
        write_roots=[out], allowed_imports=job["allowed"], official_modules=job["official"])

mod = load_module(job["module"])
res = {}
if mode == "compress":
    torch.manual_seed(step_seed(recipe.seed, 0))
    view = calibration_view(pool, job.get("max_calib"))
    t0 = time.perf_counter()
    state = mod.compress({k: v.clone() for k, v in ck["model"].items()}, dict(ck["model_config"]), view,
                         recipe.seed, params)
    res["seconds"] = time.perf_counter() - t0
    res["positions_read"] = view.used()
    torch.save(to_cpu(state), os.path.join(out, "state.pt"))
elif mode == "segment":
    a, b = int(job["a"]), int(job["b"])
    warm = mod.Trainer(target, state_warm, dict(params), device)     # untimed warm-up step, then discarded
    run_steps(warm, pool, recipe, a, a + 1, device)
    del warm
    sync()
    t0 = time.perf_counter()
    trainer = mod.Trainer(target, state_in, dict(params), device)
    res["init_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    res["losses"] = run_steps(trainer, pool, recipe, a, b, device)
    sync()
    res["train_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    state = to_cpu(trainer.state())
    res["state_seconds"] = time.perf_counter() - t0
    res["foreign_rows"], res["forwarded_rows"] = foreign["rows"], foreign["forwarded"]
    torch.save(state, os.path.join(out, "state.pt"))
elif mode == "export":
    art = os.path.join(out, "artifact")
    os.makedirs(art)
    t0 = time.perf_counter()
    mod.export(state_in, Path(art))
    res["seconds"] = time.perf_counter() - t0
else:
    raise ValueError(mode)
with open(os.path.join(out, "result.json"), "w") as f:
    json.dump(res, f)
'''

PASS_ENV = ("PATH", "SYSTEMROOT", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES", "CUBLAS_WORKSPACE_CONFIG", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


WORKER_MAX_FILE_BYTES = 4 << 30         # any single file a worker writes (a training state with optimiser)
MAX_ARTIFACT_BYTES = 200_000_000          # an exported artifact (ranked entries are far smaller)
MAX_ARTIFACT_FILES = 1000


class WorkerError(RuntimeError):
    pass


def run_job(mode: str, entry: str | Path, recipe: dict, device: str, timeout: float, *, target: str | Path | None = None,
            pool: str | Path | None = None, state_in: str | Path | None = None, keep_artifact_to: Path | None = None,
            **extra) -> dict:
    """Run one participant call in a guarded process. Returns the result dict; for compress/segment it holds
    `state` (loaded with weights_only=True); for export, `keep_artifact_to` receives the artifact folder."""
    with tempfile.TemporaryDirectory(prefix="audit_job_") as tmp:
        tmp = Path(tmp)
        module_dir, out, inputs = tmp / "module", tmp / "out", tmp / "in"
        for d in (module_dir, out, inputs):
            d.mkdir()
        shutil.copyfile(entry, module_dir / "submission.py")
        job = {"mode": mode, "repo": str(REPO), "out": str(out), "device": device, "recipe": recipe,
               "module": str(module_dir / "submission.py"), "module_dir": str(module_dir),
               "allowed": sorted(ALLOWED_IMPORTS), "official": sorted(ALLOWED_OFFICIAL), **extra}
        if target is not None:
            job["target"] = str(Path(target).resolve())
        if pool is not None:
            job["pool"] = str(Path(pool).resolve())
        if state_in is not None:
            shutil.copyfile(state_in, inputs / "state.pt")      # the worker loads it before its guard
            job["state_in"] = str(inputs / "state.pt")
        (tmp / "job.json").write_text(json.dumps(job))
        env = {k: v for k, v in os.environ.items() if k in PASS_ENV or k.startswith(("CUDA_", "PYTORCH_"))}
        env.update({"PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(out), "CUDA_CACHE_PATH": str(out / ".nv"),
                    "HOME": str(out)})
        ro = [str(REPO / "src"), str(REPO / "challenge"), str(module_dir), str(inputs)]
        ro += [str(Path(job[k])) for k in ("target", "pool") if k in job]
        cmd = os_sandbox([sys.executable, "-I", "-c", _RUNNER, str(tmp / "job.json")], ro + [str(tmp / "job.json")],
                         [str(out)], gpu=not device.startswith("cpu"))
        err_path = tmp / "stderr.txt"
        with open(err_path, "w") as err:
            proc = subprocess.Popen(cmd, cwd=out, env=env, stdout=subprocess.PIPE, stderr=err, text=True,
                                    preexec_fn=resource_limits(WORKER_MAX_FILE_BYTES) if os.name == "posix" else None)
            watchdog = threading.Timer(timeout, proc.kill)  # kills the worker even while we wait for output
            watchdog.start()
            t_ready = None
            try:
                line = proc.stdout.readline(64)          # the runner prints READY before loading participant code
                if line.strip() == "READY":
                    t_ready = time.monotonic()
                proc.stdout.close()
                proc.wait()
            finally:
                timed_out = not watchdog.is_alive()
                watchdog.cancel()
            t_end = time.monotonic()
            if timed_out and proc.returncode not in (0, None):
                raise WorkerError(f"{mode}: exceeded the time limit of {timeout:.0f}s")
        result_path = out / "result.json"
        if proc.returncode != 0 or not result_path.is_file() or t_ready is None:
            tail = err_path.read_text().strip().splitlines()[-3:]
            raise WorkerError(f"{mode} failed: " + " | ".join(tail))
        res = json.loads(result_path.read_text())
        # wall-clock time measured HERE, from READY (before participant code loads) to exit: participant code
        # cannot change this clock, while it could tamper with the timings it reports itself
        res["wall_seconds"] = t_end - t_ready
        if mode in ("compress", "segment"):
            res["state"] = torch.load(out / "state.pt", map_location="cpu", weights_only=True)
        if mode == "export" and keep_artifact_to is not None:
            files = [f for f in (out / "artifact").rglob("*")]
            if any(f.is_symlink() for f in files):
                raise WorkerError("export wrote a link into the artifact")
            total = sum(f.stat().st_size for f in files if f.is_file())
            if total > MAX_ARTIFACT_BYTES or len(files) > MAX_ARTIFACT_FILES:
                raise WorkerError(f"export wrote {total:,} bytes in {len(files)} files (caps {MAX_ARTIFACT_BYTES:,}, "
                                  f"{MAX_ARTIFACT_FILES})")
            shutil.copytree(out / "artifact", keep_artifact_to, symlinks=False)
        return res
