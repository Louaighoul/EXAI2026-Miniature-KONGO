"""Command-line entry points.

Organisers:
  python -m challenge.cli build-pool     --target T.pt --out pool.npz --n 1000000
  python -m challenge.cli build-evalset  --target T.pt --root <dataset> --out eval.npz [--reference R.pt]
  python -m challenge.cli build-format-kit --target T.pt --out format_kit.npz   (released to participants)
  python -m challenge.cli audit          --submission DIR --target T.pt --pool pool.npz --audit-seed S
  python -m challenge.cli score          --submission DIR --target T.pt --evalset eval.npz
Participants (run from the kit's code/ folder):
  python -m challenge.cli produce        --module my_submission.py --target ../data/miniature_target.pt \\
                                         --pool ../data/miniature_finetune_set.npz --recipe recipe.json --team NAME --out DIR
  python -m challenge.cli audit          --submission DIR --target ../data/miniature_target.pt \\
                                         --pool ../data/miniature_finetune_set.npz --audit-seed 1
  python -m challenge.cli score          --submission DIR --target ../data/miniature_target.pt \\
                                         --evalset ../data/miniature_format_check_set.npz
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from challenge.audit import run_audit  # noqa: E402
from challenge.driver import load_target, produce_submission  # noqa: E402
from challenge.pool import build_pool_from_selfplay  # noqa: E402
from challenge.scorer import build_eval_set, save_result, score_submission  # noqa: E402
from challenge.spec import AuditConfig, Recipe  # noqa: E402


def lichess_positions(root: str, derived: str, split: str, n: int, seed: int):
    """Sample positions from a Lichess split: arrays for the eval set + the human moves."""
    from src.data.lichess_dataset import LichessData
    data = LichessData(root, derived)
    idx = np.sort(np.random.default_rng(seed).permutation(data.indices(split))[:n])
    b = data.batch(idx)
    legal = np.zeros((len(idx), 4192), bool)
    legal[b["rows"], b["moves"]] = True
    return {"planes": b["planes"], "aux": b["aux"], "elo": b["elo"], "legal": legal}, b["played"]


def build_format_kit(target, out: str, n: int, n_puzzles: int, seed: int, device: str) -> str:
    """An evaluation set in the official format, built only from target self-play (no real games or
    puzzles), so participants can check that a submission decodes, fits and scores end to end.
    It is NOT a measure of the final score: no human moves (so no teacher-specific subset), and its
    "puzzles" are lone self-play positions whose accepted move is the target's own choice."""
    from src.compress.selfplay import selfplay_positions
    from src.data.board import fill_empty_history
    parts, have, r = [], 0, 0
    while have < n + n_puzzles:  # keep playing until there are enough positions
        p = selfplay_positions(target, n_games=max(64, (n + n_puzzles) // 30), max_plies=120, device=device,
                               seed=seed * 1000 + r, keep_prob=0.5)
        parts.append(p)
        have += len(p["planes"])
        r += 1
    sp = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    m = len(sp["planes"])
    order = np.random.default_rng(seed).permutation(m)
    take, ptake = np.sort(order[:n]), np.sort(order[n:n + n_puzzles])
    pos = {"planes": sp["planes"][take].numpy(), "aux": sp["aux"][take].numpy(),
           "elo": sp["elo"][take].numpy(), "legal": sp["legal"][take].numpy()}
    lone = sp["planes"][ptake].numpy().copy()
    lone[:, 13:] = 0
    lone = fill_empty_history(lone)                     # presented like puzzles (history filled)
    legal = sp["legal"][ptake].numpy()
    from challenge.scorer import _csr_mask, _forward
    from src.model.chessformer import normalise_elo
    from challenge.pool import dense_to_csr
    pe = np.tile(normalise_elo([2400, 2400]).numpy(), (len(lone), 1)).astype(np.float32)
    off, idx = dense_to_csr(legal)
    top = _forward(target, lone, sp["aux"][ptake].numpy(), pe, _csr_mask(off, idx, np.arange(len(lone))),
                   device).argmax(-1).numpy()
    accept = np.zeros_like(legal)
    accept[np.arange(len(lone)), top] = True
    puzzles = {"planes": lone, "aux": sp["aux"][ptake].numpy(), "legal": legal, "accept": accept,
               "mate1": np.zeros(len(lone), bool)}
    return str(build_eval_set(target, pos, out, device, human_moves=None, puzzles=puzzles))


def lichess_puzzles(path: str, n: int):
    """Puzzle sample (.npz from src.eval.lichess_puzzles) -> arrays; mate-in-one accepts any mate.
    Puzzles have no game history: they are encoded with encode_position (spec PUZZLE_HISTORY)."""
    import chess
    from src.data.board import encode_position as encode, legal_indices, move_to_ours
    from src.data.lichess import record_to_board, vocab
    s = np.load(path)
    recs, mv, mate1 = s["records"][:n], s["move"][:n], s["mate1"][:n]
    planes, aux, legal, accept = [], [], [], []
    V = vocab()
    for r, m, m1 in zip(recs, mv, mate1):
        b = record_to_board(r)
        p, a = encode(b)
        planes.append(p)
        aux.append(a)
        lg = np.zeros(4192, bool)
        lg[legal_indices(b)] = True
        ac = np.zeros(4192, bool)
        ac[move_to_ours(b, chess.Move.from_uci(V[int(m)]))] = True
        if m1:
            for mvv in list(b.legal_moves):
                b2 = b.copy(stack=False)
                b2.push(mvv)
                if b2.is_checkmate():
                    ac[move_to_ours(b, mvv)] = True
        legal.append(lg)
        accept.append(ac)
    return {"planes": np.stack(planes), "aux": np.stack(aux), "legal": np.stack(legal),
            "accept": np.stack(accept), "mate1": np.asarray(mate1, bool)}


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("build-pool")
    p.add_argument("--target", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")

    p = sub.add_parser("build-evalset")
    p.add_argument("--target", required=True)
    p.add_argument("--root", required=True, help="Lichess dataset root (hidden test split is used)")
    p.add_argument("--derived", default="data/lichess")
    p.add_argument("--split", default="test")
    p.add_argument("--n", type=int, default=20_000)
    p.add_argument("--reference", default="", help="independent model for the teacher-specific subset")
    p.add_argument("--puzzles", default="", help="puzzle sample .npz (e.g. data/lichess/puzzles_test.npz)")
    p.add_argument("--n-puzzles", type=int, default=5_000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")

    p = sub.add_parser("build-format-kit", help="small self-play evaluation set for participants (format checks only)")
    p.add_argument("--target", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=2048)
    p.add_argument("--n-puzzles", type=int, default=256)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--device", default="cuda")

    p = sub.add_parser("produce")
    p.add_argument("--module", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--pool", required=True, help="the official fine-tuning set (data/miniature_finetune_set.npz)")
    p.add_argument("--recipe", required=True, help="JSON: seed, batch_size, steps, checkpoint_every, params")
    p.add_argument("--team", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")

    p = sub.add_parser("audit")
    p.add_argument("--submission", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--audit-seed", type=int, required=True, help="organisers' secret, drawn after the deadline")
    p.add_argument("--config", default="", help="JSON overriding AuditConfig fields")
    p.add_argument("--behaviour-set", default="", help="positions for the behaviour check (default: the fine-tuning set)")
    p.add_argument("--all-segments", action="store_true", help="replay every checkpoint interval")
    p.add_argument("--stop-early", action="store_true", help="stop at the first failed check")
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda")

    p = sub.add_parser("score")
    p.add_argument("--submission", required=True)
    p.add_argument("--target", required=True)
    p.add_argument("--evalset", required=True)
    p.add_argument("--audit-report", default="", help="attach the audit result to the score file")
    p.add_argument("--out", default="")
    p.add_argument("--device", default="cuda")

    a = ap.parse_args()
    if a.cmd == "build-pool":
        target, _ = load_target(a.target, a.device)
        print("pool sha256", build_pool_from_selfplay(target, a.out, a.n, a.seed, a.device))
    elif a.cmd == "build-format-kit":
        target, _ = load_target(a.target, a.device)
        print("wrote", build_format_kit(target, a.out, a.n, a.n_puzzles, a.seed, a.device))
    elif a.cmd == "build-evalset":
        target, _ = load_target(a.target, a.device)
        positions, human = lichess_positions(a.root, a.derived, a.split, a.n, a.seed)
        reference = load_target(a.reference, a.device)[0] if a.reference else None
        puzzles = lichess_puzzles(a.puzzles, a.n_puzzles) if a.puzzles else None
        print("wrote", build_eval_set(target, positions, a.out, a.device, human_moves=human,
                                      reference=reference, puzzles=puzzles))
    elif a.cmd == "produce":
        recipe = Recipe(**json.loads(Path(a.recipe).read_text()))
        print("wrote", produce_submission(a.module, a.target, a.pool, recipe, a.out, a.team, a.device))
    elif a.cmd == "audit":
        cfg = AuditConfig(**json.loads(Path(a.config).read_text())) if a.config else AuditConfig()
        rep = run_audit(a.submission, a.target, a.pool, cfg, a.audit_seed, a.device,
                        behaviour_path=a.behaviour_set or None, all_segments=a.all_segments, stop_early=a.stop_early)
        print(json.dumps({c["check"]: c["passed"] for c in rep["checks"]}, indent=1), "\nPASSED" if rep["passed"] else "\nFLAGGED")
        if a.out:
            save_result(rep, a.out)
    elif a.cmd == "score":
        _, ck = load_target(a.target, "cpu")
        res = score_submission(a.submission, dict(ck["model_config"]), a.evalset, device=a.device)
        if a.audit_report:
            res["audit_passed"] = bool(json.loads(Path(a.audit_report).read_text())["passed"])
        print(json.dumps(res, indent=1))
        if a.out:
            save_result(res, a.out)


if __name__ == "__main__":
    main()
