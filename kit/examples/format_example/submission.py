"""Format example: a complete, valid submission that does NOT compress anything.

It only shows the contract (challenge/interface.py) and how a run must be written so that the audit can
replay it. Its artifact is the target in 16-bit floats (~57 MB): it compresses nothing. Replace every part
with your own method.

  compress   official weights -> the initial state (here: the weights, unchanged, in fp32)
  Trainer    one optimisation step per train_step; state() returns everything needed to resume exactly
  export     state -> the files in artifact/ (their size is scored)
  decode     artifact/ -> (model_config, state_dict) for the official model code; runs in the sandbox

recipe.params: lr (0.0, so by default training changes nothing; any value works with the audit)
Try it, from the kit's code/ folder:
  python -m challenge.cli produce --module ../examples/format_example/submission.py \
      --target ../data/miniature_target.pt --pool ../data/miniature_finetune_set.npz \
      --recipe ../examples/format_example/recipe.json --team example --out ../example_submission/
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call

from src.model.chessformer import Chessformer, ModelConfig
from src.train.losses import masked_log_softmax


def compress(target_state: dict, model_config: dict, pool, seed: int, params: dict) -> dict:
    # Must be deterministic for a given seed: the audit re-runs it and compares with checkpoint 0.
    return {"config": dict(model_config), "step": 0,
            "weights": {k: v.detach().float().cpu().clone() for k, v in target_state.items()}}


class Trainer:
    def __init__(self, target, state: dict, params: dict, device: str):
        self.target, self.device = target, device
        self.config, self.step = state["config"], int(state["step"])
        self.model = Chessformer(ModelConfig.from_dict(self.config)).to(device)
        self.weights = {k: v.to(device).float().requires_grad_(v.is_floating_point())
                        for k, v in state["weights"].items()}
        self.lr = float(params.get("lr", 0.0))
        # Plain SGD keeps no optimiser state. With an optimiser that does (momentum, Adam, schedules),
        # put that state in state() and restore it here, or the audit's replay will not match.

    def train_step(self, batch: dict) -> float:
        elo = batch["elo"] if self.model.cfg.elo_inputs else None
        with torch.no_grad():
            tp, _ = self.target(batch["planes"], batch["aux"], elo)
        sp, _ = functional_call(self.model, self.weights, (batch["planes"], batch["aux"], elo))
        t_lp, s_lp = masked_log_softmax(tp, batch["legal"]), masked_log_softmax(sp, batch["legal"])
        loss = (t_lp.exp() * (t_lp - s_lp).masked_fill(~batch["legal"], 0.0)).sum(-1).mean()
        trainable = [v for v in self.weights.values() if v.requires_grad]
        grads = torch.autograd.grad(loss, trainable, allow_unused=True)  # the value head is unused here
        with torch.no_grad():
            for v, g in zip(trainable, grads):
                if g is not None:
                    v -= self.lr * g
        self.step += 1
        return float(loss.detach())

    def state(self) -> dict:
        return {"config": self.config, "step": self.step,
                "weights": {k: v.detach().cpu().clone() for k, v in self.weights.items()}}


def export(state: dict, out_dir: Path) -> None:
    out = Path(out_dir)
    arrays = {k.replace(".", "__"): v.numpy().astype(np.float16) for k, v in state["weights"].items()}
    np.savez(out / "weights.npz", **arrays)
    (out / "config.json").write_text(json.dumps(state["config"]))


def decode(artifact_dir: Path) -> tuple[dict, dict]:
    # Read only files inside artifact_dir: the sandbox refuses everything else.
    a = Path(artifact_dir)
    config = json.loads((a / "config.json").read_text())
    with np.load(a / "weights.npz") as z:
        sd = {k.replace("__", "."): torch.from_numpy(z[k].astype(np.float32)) for k in z.files}
    return config, sd
