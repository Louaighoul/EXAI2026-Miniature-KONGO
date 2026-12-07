"""Shared paths. Set MINIATURE_KIT to the unzipped kit folder (the one holding code/ and data/)."""
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
KIT = Path(os.environ.get("MINIATURE_KIT", REPO / "kit"))
CODE, DATA = KIT / "code", KIT / "data"
TARGET = DATA / "miniature_target.pt"
POOL = DATA / "miniature_finetune_set.npz"
FORMAT_CHECK = DATA / "miniature_format_check_set.npz"
SUBMISSION = REPO / "submission.py"
sys.path.insert(0, str(CODE))


def load_submission():
    import importlib.util
    spec = importlib.util.spec_from_file_location("submission", SUBMISSION)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
