"""The submission contract.

A submission folder contains `manifest.json`, the participant module
(`submission.py`), `checkpoints/`, `artifact/` and `losses.json`.
The module must define:

    def compress(target_state: dict, model_config: dict, pool: OfficialPool, seed: int, params: dict) -> dict
        Turn the official weights into the initial compressed state (before any
        fine-tuning). May read the official pool for calibration. Must be
        deterministic for a given seed. `params` is recipe.params. The returned dict is the participant's own
        format; it is what `Trainer` resumes from.

    class Trainer:
        def __init__(self, target: Chessformer, state: dict, params: dict, device: str)
            Resume from `state` (the output of `compress` or of `state()`).
            `target` is the official model, frozen, for use as a teacher.
        def train_step(self, batch: dict) -> float
            One optimisation step on `batch` (planes, aux, elo, legal; see pool.py).
            Returns the loss.
        def state(self) -> dict
            Everything needed to resume exactly: weights, optimiser state, etc.

    def export(state: dict, out_dir: Path) -> None
        Write the compressed artifact (the files whose size is scored).

    def decode(artifact_dir: Path) -> tuple[dict, dict]
        Return (model_config, state_dict) for the official model code
        (src.model.chessformer.Chessformer). Must read only `artifact_dir`.

Rules enforced by the audit (challenge/audit.py): the run must be produced by
challenge/driver.py (which fixes data order, seeds and checkpointing); every
checkpoint must be reproducible from the previous one; the artifact must be
the export of the final checkpoint. Scored size = bytes in `artifact/` plus
the size of the participant module (so weights cannot hide in code).
"""
from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

REQUIRED = ("compress", "Trainer", "export", "decode")


class SubmissionError(RuntimeError):
    pass


def load_module(path: str | Path):
    """Import the participant module from a file under a unique name."""
    path = Path(path)
    if not path.is_file():
        raise SubmissionError(f"missing participant module {path}")
    name = f"_submission_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception as e:  # noqa: BLE001 - any failure in participant code is a submission error
        raise SubmissionError(f"importing {path.name} failed: {e!r}") from e
    missing = [n for n in REQUIRED if not hasattr(mod, n)]
    if missing:
        raise SubmissionError(f"{path.name} does not define {', '.join(missing)}")
    return mod
