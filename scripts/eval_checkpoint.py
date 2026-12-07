"""Quick quality check of one checkpoint: export -> decode -> Top-1 / Top-3 against the target's stored
answers on the format check set (never trained on), and the score estimate.
usage: python eval_checkpoint.py <run_dir>/checkpoints/step_XXXXXXX.pt"""
import pathlib
import sys
import tempfile

import numpy as np
import torch
from _paths import FORMAT_CHECK, SUBMISSION, load_submission
from src.model.chessformer import Chessformer, ModelConfig
from src.train.losses import masked_log_softmax

sub = load_submission()
st = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
out = pathlib.Path(tempfile.mkdtemp())
sub.export(st, out)
size_mb = ((out / "m").stat().st_size + SUBMISSION.stat().st_size) / 1e6
cfg, sd = sub.decode(out)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = Chessformer(ModelConfig.from_dict(cfg)).to(dev).eval()
m.load_state_dict(sd)
z = np.load(FORMAT_CHECK)
off, li, n = z["legal_off"], z["legal_idx"], len(z["planes"])
top = []
for a in range(0, n, 512):
    idx = np.arange(a, min(n, a + 512))
    legal = torch.zeros(len(idx), 4192, dtype=torch.bool)
    for j, i in enumerate(idx):
        legal[j, torch.from_numpy(li[off[i]:off[i + 1]].astype(np.int64))] = True
    with torch.no_grad():
        p, _ = m(*(torch.from_numpy(z[k][idx]).to(dev) for k in ("planes", "aux", "elo")))
    top.append(masked_log_softmax(p, legal.to(dev)).topk(3, -1).indices.cpu())
top = torch.cat(top)
tt = torch.from_numpy(z["teacher_top"].astype(np.int64))
top1 = (top[:, 0] == tt).float().mean().item()
top3 = (top == tt[:, None]).any(1).float().mean().item()
q = top1 ** 0.7 * top3 ** 0.3  # the format check set has no mate-in-one puzzles
print(f"top1 {top1:.4f}  top3 {top3:.4f}  Q(no mate) {q:.4f}  size {size_mb:.3f} MB  "
      f"score ~ Q^2*exp(-0.115*MB) = {q * q * np.exp(-0.115 * size_mb):.4f}")
