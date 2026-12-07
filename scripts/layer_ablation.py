"""How much does each of the 12 transformer layers matter? Zero one layer at a time (a zeroed pre-norm
block is an exact identity) and measure top-1 agreement with the full target on 1,000 positions."""
import numpy as np
import torch
from _paths import TARGET, POOL
from src.model.chessformer import Chessformer, ModelConfig
from src.train.losses import masked_log_softmax

ck = torch.load(TARGET, map_location="cpu", weights_only=True)
print(ck["model_config"])
z = np.load(POOL)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = Chessformer(ModelConfig.from_dict(ck["model_config"])).to(dev).eval()
idx = np.arange(9000, 10000)
pl, ax, el = (torch.from_numpy(z[k][idx]).to(dev) for k in ("planes", "aux", "elo"))
off, li = z["legal_off"], z["legal_idx"]
legal = torch.zeros(len(idx), 4192, dtype=torch.bool)
for j, i in enumerate(idx):
    legal[j, torch.from_numpy(li[off[i]:off[i + 1]].astype(np.int64))] = True
legal = legal.to(dev)
with torch.no_grad():
    m.load_state_dict(ck["model"])
    ref = masked_log_softmax(m(pl, ax, el)[0], legal).argmax(-1)
    for L in range(12):
        sd = {k: (torch.zeros_like(v) if k.startswith(f"blocks.{L}.") else v) for k, v in ck["model"].items()}
        m.load_state_dict(sd)
        agree = (masked_log_softmax(m(pl, ax, el)[0], legal).argmax(-1) == ref).float().mean().item()
        print(f"layer {L:2d} removed -> top-1 agreement {agree:.3f}")
