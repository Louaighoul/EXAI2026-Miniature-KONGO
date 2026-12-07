"""Submission manifest, audit and scoring configuration, and shared helpers."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

MANIFEST = "manifest.json"
ENTRY = "submission.py"
CHECKPOINT_DIR = "checkpoints"
ARTIFACT_DIR = "artifact"
LOSSES = "losses.json"

# How puzzles (positions without game history) are presented to models, for the target and for
# every submission alike: empty history slots are filled with the nearest earlier known position
# (src.data.board.encode_position). With empty history the target solves 21% of mate-in-one
# puzzles, with filled history 96% (reports/e1-mate-in-one-diagnosis.md).
PUZZLE_HISTORY = "filled"
PUZZLE_ELO = 2400  # both rating inputs when solving puzzles


def checkpoint_name(step: int) -> str:
    return f"step_{step:07d}.pt"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


class ManifestError(ValueError):
    pass


MAX_MANIFEST_BYTES = 8192
MAX_PARAMS = 32
MAX_PARAM_STRING = 64


def params_problems(params: dict) -> list[str]:
    """recipe.params are settings, not data: at most MAX_PARAMS keys, each a number, a boolean or a short
    string (lists and dicts could carry weights or positions that are neither counted nor replayed)."""
    if not isinstance(params, dict):
        return ["params must be a JSON object"]
    problems = []
    if len(params) > MAX_PARAMS:
        problems.append(f"params has {len(params)} keys (cap {MAX_PARAMS})")
    for k, v in params.items():
        if not isinstance(k, str) or len(k) > MAX_PARAM_STRING:
            problems.append(f"params key {str(k)[:20]!r}: keys are strings of at most {MAX_PARAM_STRING} characters")
        elif isinstance(v, bool) or isinstance(v, int) or (isinstance(v, float) and v == v and abs(v) != float("inf")):
            continue
        elif isinstance(v, str) and len(v) <= MAX_PARAM_STRING:
            continue
        else:
            problems.append(f"params[{k!r}]: only numbers, booleans and strings of at most {MAX_PARAM_STRING} "
                            f"characters are allowed")
    return problems


@dataclass
class Recipe:
    """How the participant's fine-tuning runs. `params` is passed unchanged to the
    participant's Trainer (learning rate, bit widths, ...)."""
    seed: int
    batch_size: int
    steps: int
    checkpoint_every: int
    params: dict = field(default_factory=dict)

    def checkpoint_steps(self) -> list[int]:
        """Steps at which a checkpoint must exist: 0 (the initial compressed model),
        every `checkpoint_every` steps, and the last step."""
        s = list(range(0, self.steps + 1, self.checkpoint_every))
        if s[-1] != self.steps:
            s.append(self.steps)
        return s


@dataclass
class Manifest:
    team: str
    target_sha256: str
    pool_sha256: str
    recipe: Recipe
    entry: str = ENTRY

    @classmethod
    def from_dict(cls, d: dict) -> "Manifest":
        try:
            r = d["recipe"]
            recipe = Recipe(seed=int(r["seed"]), batch_size=int(r["batch_size"]), steps=int(r["steps"]),
                            checkpoint_every=int(r["checkpoint_every"]), params=dict(r.get("params", {})))
            m = cls(team=str(d["team"]), target_sha256=str(d["target_sha256"]),
                    pool_sha256=str(d["pool_sha256"]), recipe=recipe, entry=str(d.get("entry", ENTRY)))
        except (KeyError, TypeError, ValueError) as e:
            raise ManifestError(f"malformed manifest: {e!r}") from e
        m.validate()
        return m

    def validate(self) -> None:
        r = self.recipe
        if r.batch_size <= 0:
            raise ManifestError("batch_size must be positive")
        if r.steps < 0:
            raise ManifestError("steps must be >= 0")
        if r.checkpoint_every <= 0:
            raise ManifestError("checkpoint_every must be positive")
        if not self.team.strip():
            raise ManifestError("team must not be empty")
        bad = params_problems(r.params)
        if bad:
            raise ManifestError("; ".join(bad))
        if Path(self.entry).name != self.entry or not self.entry.endswith(".py"):
            raise ManifestError("entry must be a .py file name inside the submission folder")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def load(cls, sub_dir: str | Path) -> "Manifest":
        p = Path(sub_dir) / MANIFEST
        if not p.is_file():
            raise ManifestError(f"missing {MANIFEST}")
        if p.stat().st_size > MAX_MANIFEST_BYTES:
            raise ManifestError(f"{MANIFEST} is {p.stat().st_size:,} bytes (cap {MAX_MANIFEST_BYTES:,})")
        try:
            return cls.from_dict(json.loads(p.read_text()))
        except json.JSONDecodeError as e:
            raise ManifestError(f"{MANIFEST} is not valid JSON: {e}") from e

    def save(self, sub_dir: str | Path) -> None:
        (Path(sub_dir) / MANIFEST).write_text(json.dumps(self.to_dict(), indent=2))


@dataclass
class AuditConfig:
    """Defaults = the official values except the hardware-specific compute limit (challenge/official_audit.json).
    Calibration: scripts/calibrate_audit.py and docs/TEST_SUBMISSIONS.md."""
    compression_rel_tol: float = 1e-4   # relative L2 distance, per tensor
    segment_tol: float = 0.02           # replay distance / segment length in weight space
    # replayed losses vs the logged ones (largest relative gap over the segment's steps); None disables it.
    # Honest replays reproduce the logged losses (gap <= 1.2e-6 on the same GPU); an edited checkpoint does not.
    max_loss_gap: float | None = 1e-3
    n_segments: int = 3
    final_abs_tol: float = 1e-6
    max_code_bytes: int = 200_000
    decode_seconds: float = 300.0       # time limit for the sandboxed decode() (CPU)
    max_positions: int = 25_000_000     # fine-tuning budget: recipe steps x batch size (rule R3)
    # compute per step: replayed segments may take at most this many seconds per 1,000 positions. It is
    # hardware-specific, so it is set in the official audit configuration (challenge/official_audit.json,
    # for the organisers' audit GPU), not here. None disables the check.
    max_seconds_per_1k_positions: float | None = None
    allowed_config_changes: tuple[str, ...] = ()  # organiser option, empty (off) in the official challenge
    # Hardening (2026-12-01):
    # at most this many checkpoint intervals (so the replayed ones cover a real share of the run)
    max_intervals: int | None = 64
    # compress() calibrates, it does not train: at most this many seconds, and at most this many positions
    # read from the fine-tuning set (through a counted view, challenge.driver.calibration_view)
    compress_seconds: float | None = 300.0
    max_calib_positions: int | None = 131_072
    # other participant calls the audit times (seconds per call)
    trainer_init_seconds: float | None = 120.0
    state_seconds: float | None = 60.0
    export_seconds: float | None = 300.0
    # trajectory check: no checkpoint interval may move the whole state more (per step) than this many times
    # the median interval, nor any single float tensor more than `max_tensor_step_ratio` times its own median.
    # Honest runs: whole state <= 4.5x, single tensors <= ~24x; weights swapped in mid-run: far more.
    max_step_ratio: float | None = 20.0
    max_tensor_step_ratio: float | None = 100.0
    # segment replays, tensor by tensor: |replay - submitted| / |submitted - start| for every float tensor
    # (a large dummy tensor cannot hide the others)
    max_tensor_segment_ratio: float | None = 0.5
    # behaviour check: replayed and submitted checkpoints are exported, decoded and compared on this many
    # positions drawn with the audit seed; at most this share of different top moves
    behaviour_positions: int = 8192
    max_behaviour_diff: float | None = 0.003


@dataclass
class ScoreConfig:
    # Q = Top1^(7/15) * Top3^(3/15) * Mate^(5/15) (keys are the scorer's result names). Moulay's
    # Top1^0.35 * Top3^0.15 * Spec^0.25 * Mate^0.25 without Spec (dropped 1 Dec), same proportions.
    exponents: dict = field(default_factory=lambda: {
        "agreement": 7 / 15, "top3_agreement": 3 / 15, "mate_ratio": 5 / 15})
    # Final score = sqrt(Q * exp(-size_k * size_MB)), size_MB = bytes of submission.py + artifact/ / 1e6.
    # size_k = ln 2 / median size of the organisers' 22 experiment models (2.99 MB): the size factor halves
    # every 3 MB. Fixed before the event; never computed from submissions.
    size_k: float = 0.23


def to_cpu(obj):
    """Recursively move tensors to CPU (for saving participant states)."""
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_cpu(v) for v in obj)
    return obj


def flatten_tensors(obj, prefix: str = "") -> dict[str, torch.Tensor]:
    """All floating-point tensors inside a nested dict/list structure, by path."""
    out: dict[str, torch.Tensor] = {}
    if torch.is_tensor(obj):
        if obj.is_floating_point():
            out[prefix] = obj.detach().float().cpu()
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.update(flatten_tensors(v, f"{prefix}/{k}" if prefix else str(k)))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            out.update(flatten_tensors(v, f"{prefix}/{i}" if prefix else str(i)))
    return out
