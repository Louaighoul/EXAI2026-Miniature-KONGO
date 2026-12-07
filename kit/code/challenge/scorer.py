"""Hidden evaluation set and scoring of a decoded artifact.

The evaluation set stores positions together with the target model's own
outputs, so scoring needs only the decoded submission (no target forward pass):
  agreement            share of positions where the submission plays the target's move (Top1)
  top3_agreement       share of positions where the target's move is among the submission's 3 most likely
                       legal moves (Top3)
  kl                   KL(target || submission) over legal moves, nats
  specific_agreement   agreement on "teacher-specific" positions, where the target's move
                       differs from the human move and from an independent reference model (reported only)
  sweep_agreement      agreement averaged over fixed rating inputs (e.g. 1800 / 2200 / 2600)
  puzzle_accuracy      first-move puzzle accuracy (any mating move counts in mate-in-one)
  puzzle_retention     puzzle accuracy relative to the target's own (reported)
  puzzle_agreement     agreement with the target's move on the puzzle positions (reported)
  mate_ratio           mate-in-one puzzles solved by the submission / solved by the target (Mate)
  quality              Q = Top1^(7/15) * Top3^(3/15) * Mate^(5/15) (spec.ScoreConfig, quality_q)
  score                final score = sqrt(Q * exp(-0.23 * size in MB)) (final_score; it needs the size, so
                       score_submission sets it, not score_model)
All forward passes run in fp32, so the stored target answers do not depend on arithmetic precision.
Puzzles are stored already encoded per spec PUZZLE_HISTORY (history filled); build_eval_set
refuses a puzzle set that looks encoded with empty history.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from src.data.movemap import POLICY_SIZE
from src.model.chessformer import Chessformer, ModelConfig, count_params, normalise_elo
from src.train.losses import masked_log_softmax

from .sandbox import decode_sandboxed, submission_bytes
from .pool import dense_to_csr
from .spec import ARTIFACT_DIR, PUZZLE_ELO, PUZZLE_HISTORY, AuditConfig, Manifest, ScoreConfig


MAX_BLANK_HISTORY = 0.5  # a puzzle set with more empty-history positions than this was not encoded per spec


def empty_history_fraction(planes) -> float:
    """Share of positions whose previous-position slot is empty (no pieces at all)."""
    p = np.asarray(planes)
    return float((~p[:, 13:25].any(axis=(1, 2))).mean()) if len(p) else 0.0


def _csr_mask(off, idx, rows) -> torch.Tensor:
    m = torch.zeros(len(rows), POLICY_SIZE, dtype=torch.bool)
    for j, i in enumerate(rows):
        m[j, torch.from_numpy(idx[off[i]:off[i + 1]].astype(np.int64))] = True
    return m


@torch.no_grad()
def _forward(model, planes, aux, elo, legal, device, batch=512):
    """-> log-probabilities over legal moves [N, POLICY_SIZE] (float32, -inf off the legal set)."""
    outs = []
    for s in range(0, len(planes), batch):
        p = torch.as_tensor(planes[s:s + batch]).to(device)
        a = torch.as_tensor(aux[s:s + batch]).to(device)
        e = torch.as_tensor(elo[s:s + batch]).float().to(device)
        lg = legal[s:s + batch].to(device)
        pol, _ = model(p, a, e if model.cfg.elo_inputs else None)  # fp32: identical numerics for target and submissions
        outs.append(masked_log_softmax(pol, lg).cpu())
    return torch.cat(outs)


def build_eval_set(target, positions: dict, out: str | Path, device: str = "cpu",
                   sweep_elos: tuple[float, ...] = (1800, 2200, 2600),
                   human_moves: np.ndarray | None = None, reference=None, puzzles: dict | None = None) -> Path:
    """positions: planes, aux, elo (normalised), legal (dense bool or (off, idx)).
    puzzles (optional): planes, aux, legal, accept (dense bool of accepted moves), mate1 (bool)."""
    planes, aux, elo = positions["planes"], positions["aux"], np.asarray(positions["elo"], np.float32)
    legal = positions["legal"]
    off, idx = legal if isinstance(legal, tuple) else dense_to_csr(np.asarray(legal, bool))
    rows = np.arange(len(planes))
    mask = _csr_mask(off, idx, rows)
    lp = _forward(target, planes, aux, elo, mask, device)
    top = lp.argmax(-1).numpy()
    t_logp = lp[mask].numpy().astype(np.float32)  # aligned with the CSR order (row-major, ascending moves)
    data = {"planes": planes, "aux": aux, "elo": elo, "legal_off": off, "legal_idx": idx,
            "teacher_top": top, "teacher_logp": t_logp, "sweep_elos": np.asarray(sweep_elos, np.float32)}
    sweep = []
    for r in sweep_elos:
        e = np.tile(normalise_elo([r, r]).numpy(), (len(planes), 1)).astype(np.float32)
        sweep.append(_forward(target, planes, aux, e, mask, device).argmax(-1).numpy())
    data["sweep_top"] = np.stack(sweep)
    specific = np.zeros(len(planes), bool)
    if human_moves is not None:
        specific = top != np.asarray(human_moves)
        if reference is not None:
            specific &= top != _forward(reference, planes, aux, elo, mask, device).argmax(-1).numpy()
    data["specific"] = specific
    if puzzles is not None:
        blank = empty_history_fraction(puzzles["planes"])
        if blank > MAX_BLANK_HISTORY:
            raise ValueError(f"{blank:.0%} of the puzzles have empty move history; encode them with "
                             f"src.data.board.encode_position (spec {PUZZLE_HISTORY=})")
        p_off, p_idx = dense_to_csr(np.asarray(puzzles["legal"], bool))
        a_off, a_idx = dense_to_csr(np.asarray(puzzles["accept"], bool))
        pe = np.tile(normalise_elo([PUZZLE_ELO, PUZZLE_ELO]).numpy(),
                     (len(puzzles["planes"]), 1)).astype(np.float32)
        pm = _csr_mask(p_off, p_idx, np.arange(len(pe)))
        p_top = _forward(target, puzzles["planes"], puzzles["aux"], pe, pm, device).argmax(-1).numpy()
        accept = np.asarray(puzzles["accept"], bool)
        data.update(pz_planes=puzzles["planes"], pz_aux=puzzles["aux"], pz_elo=pe, pz_legal_off=p_off,
                    pz_legal_idx=p_idx, pz_accept_off=a_off, pz_accept_idx=a_idx,
                    pz_mate1=np.asarray(puzzles["mate1"], bool),
                    pz_teacher_correct=accept[np.arange(len(pe)), p_top], pz_teacher_top=p_top,
                    pz_history=np.array(PUZZLE_HISTORY))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        np.savez(f, **data)
    return out


def score_model(model, eval_path: str | Path, device: str = "cpu") -> dict:
    d = np.load(eval_path)
    n = len(d["planes"])
    mask = _csr_mask(d["legal_off"], d["legal_idx"], np.arange(n))
    lp = _forward(model, d["planes"], d["aux"], d["elo"], mask, device)
    top = lp.argmax(-1).numpy()
    t_top = d["teacher_top"]
    t_logp = torch.from_numpy(d["teacher_logp"])
    s_logp = lp[mask]
    row = torch.repeat_interleave(torch.arange(n), torch.from_numpy(np.diff(d["legal_off"])))
    kl = torch.zeros(n).index_add_(0, row, t_logp.exp() * (t_logp - s_logp))
    top3 = lp.topk(min(3, lp.shape[-1]), dim=-1).indices.numpy()
    res = {"n_positions": n, "agreement": float((top == t_top).mean()),
           "top3_agreement": float((top3 == t_top[:, None]).any(-1).mean()), "kl": float(kl.mean())}
    spec = d["specific"]
    res["n_specific"] = int(spec.sum())
    res["specific_agreement"] = float((top[spec] == t_top[spec]).mean()) if spec.any() else None
    sweep = []
    for k, r in enumerate(d["sweep_elos"]):
        e = np.tile(normalise_elo([float(r), float(r)]).numpy(), (n, 1)).astype(np.float32)
        sweep.append(float((_forward(model, d["planes"], d["aux"], e, mask, device).argmax(-1).numpy()
                            == d["sweep_top"][k]).mean()))
    res["sweep_agreement"] = float(np.mean(sweep)) if sweep else None
    res["sweep_by_elo"] = {str(int(r)): v for r, v in zip(d["sweep_elos"], sweep)}
    if "pz_planes" in d.files:
        m = len(d["pz_planes"])
        pmask = _csr_mask(d["pz_legal_off"], d["pz_legal_idx"], np.arange(m))
        ptop = _forward(model, d["pz_planes"], d["pz_aux"], d["pz_elo"], pmask, device).argmax(-1).numpy()
        accept = _csr_mask(d["pz_accept_off"], d["pz_accept_idx"], np.arange(m)).numpy()
        ok = accept[np.arange(m), ptop]
        res["n_puzzles"] = m
        res["puzzle_accuracy"] = float(ok.mean())
        res["mate1_accuracy"] = float(ok[d["pz_mate1"]].mean()) if d["pz_mate1"].any() else None
        t_acc = float(d["pz_teacher_correct"].mean())
        res["puzzle_retention"] = float(ok.mean() / t_acc) if t_acc > 0 else None
        m1 = d["pz_mate1"]
        t_mate = float(d["pz_teacher_correct"][m1].mean()) if m1.any() else 0.0
        res["n_mate1"] = int(m1.sum())
        res["mate_ratio"] = float(ok[m1].mean() / t_mate) if m1.any() and t_mate > 0 else None
        if "pz_teacher_top" in d.files:  # scored: fidelity on puzzle positions, not chess knowledge
            res["puzzle_agreement"] = float((ptop == d["pz_teacher_top"]).mean())
    res["quality"] = quality_q(res)
    return res


def final_score(quality: float | None, n_bytes: int, cfg: ScoreConfig | None = None) -> float | None:
    """sqrt(Q * exp(-k * size_MB)): quality times a size factor that halves every ln2/k MB (3 MB)."""
    cfg = cfg or ScoreConfig()
    if quality is None:
        return None
    return float(np.sqrt(max(quality, 0.0) * np.exp(-cfg.size_k * n_bytes / 1e6)))


def quality_q(res: dict, cfg: ScoreConfig | None = None) -> float | None:
    """Q = prod(metric ** exponent), each metric capped at 1. A metric the evaluation set lacks is left out
    and the remaining exponents are rescaled to sum to 1 (on the format check set: Top1^0.7 * Top3^0.3)."""
    cfg = cfg or ScoreConfig()
    have = {k: e for k, e in cfg.exponents.items() if res.get(k) is not None}
    if not have:
        return None
    total = sum(have.values())
    q = 1.0
    for k, e in have.items():
        q *= max(0.0, min(float(res[k]), 1.0)) ** (e / total)
    return q


def artifact_bytes(sub_dir: str | Path, entry: str) -> int:
    """Scored size in bytes (decimal MB = 10^6 bytes): the participant module + the artifact folder,
    i.e. everything the sandboxed decoder can see."""
    return submission_bytes(Path(sub_dir) / entry, Path(sub_dir) / ARTIFACT_DIR)


def decode_submission(sub_dir: str | Path, target_config: dict, cfg: AuditConfig | None = None,
                      device: str = "cpu") -> Chessformer:
    """Decode the artifact into the official model, enforcing the architecture rules."""
    sub = Path(sub_dir)
    man = Manifest.load(sub)
    return decode_files(sub / man.entry, sub / ARTIFACT_DIR, target_config, cfg, device)


def decode_files(module: str | Path, artifact_dir: str | Path, target_config: dict,
                 cfg: AuditConfig | None = None, device: str = "cpu") -> Chessformer:
    """decode_submission for a module + artifact folder without a manifest (e.g. a model compressed
    outside the official driver: it can be scored, but not audited)."""
    cfg = cfg or AuditConfig()
    mcfg, sd = decode_sandboxed(module, artifact_dir, timeout=cfg.decode_seconds)
    return model_from_decoded(mcfg, sd, target_config, cfg, device)


def model_from_decoded(mcfg: dict, sd: dict, target_config: dict, cfg: AuditConfig | None = None,
                       device: str = "cpu") -> Chessformer:
    """Official model from decoded (config, state dict), enforcing the architecture rules."""
    cfg = cfg or AuditConfig()
    diff = {k for k in set(mcfg) | set(target_config) if mcfg.get(k) != target_config.get(k)}
    illegal = diff - set(cfg.allowed_config_changes)
    if illegal:
        raise ValueError(f"model config differs from the target in {sorted(illegal)}")
    model = Chessformer(ModelConfig.from_dict(mcfg))
    model.load_state_dict({k: v.float() for k, v in sd.items()})
    if count_params(model) > count_params(Chessformer(ModelConfig.from_dict(target_config))):
        raise ValueError("decoded model is larger than the target")
    return model.to(device).eval()


def score_submission(sub_dir: str | Path, target_config: dict, eval_path: str | Path,
                     cfg: AuditConfig | None = None, device: str = "cpu") -> dict:
    man = Manifest.load(sub_dir)
    model = decode_submission(sub_dir, target_config, cfg, device)
    res = {"team": man.team, "bytes": artifact_bytes(sub_dir, man.entry)}
    res.update(score_model(model, eval_path, device))
    res["size_mb"] = res["bytes"] / 1e6
    res["score"] = final_score(res["quality"], res["bytes"])
    return res


def save_result(result: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, indent=2))
