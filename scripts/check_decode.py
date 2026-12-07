"""compress -> export -> decode in the official sandbox, for a recipe's params (no training).
Checks: every tensor at the official shape, same config, decoded weights == what the Trainer trains,
and prints the scored size (submission.py + artifact)."""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from _paths import TARGET, SUBMISSION, load_submission
from challenge.sandbox import decode_sandboxed

recipe = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else SUBMISSION.parent / "recipe.json").read_text())
sub = load_submission()
ck = torch.load(TARGET, map_location="cpu", weights_only=True)
st = sub.compress({k: v.clone() for k, v in ck["model"].items()}, dict(ck["model_config"]), None,
                  recipe["seed"], recipe["params"])
work = Path(tempfile.mkdtemp())
(work / "artifact").mkdir()
sub.export(st, work / "artifact")
shutil.copy(SUBMISSION, work / "submission.py")
cfg, sd = decode_sandboxed(str(work / "submission.py"), str(work / "artifact"))
ref = ck["model"]
assert set(sd) == set(ref), set(sd) ^ set(ref)
assert all(tuple(sd[k].shape) == tuple(ref[k].shape) for k in ref)
assert cfg == ck["model_config"]
worst = 0.0
for k, v in sub._materialise(st["w"], st["kind"], True).items():
    r = v[0] @ v[1] if isinstance(v, tuple) else v
    worst = max(worst, (r.reshape(sd[k].shape) - sd[k]).abs().max().item())
size = (work / "artifact" / "m").stat().st_size + SUBMISSION.stat().st_size
print(f"decode OK (official shapes and config); max |trained - decoded| = {worst:.2e}; size {size / 1e6:.3f} MB")
