"""Mapping between lc0's flat 1858-move policy and our 64x64 + promotion head.

Frame: everything is in the side-to-move frame (side to move plays "up" the
board, ranks mirrored when black is to move), squares 0..63 = a1..h8.

Our policy space (POLICY_SIZE = 4192):
  [0, 4096)      from*64 + to  for every non-promotion move.
                 Castling is the king moving two squares (e1g1 / e1c1).
  [4096, 4192)   promotions: 4096 + ((from_file*3 + (to_file-from_file+1))*4 + piece)
                 piece order: q, r, b, n.  from rank is always 7, to rank 8.

lc0 conventions (verified against lc0 src/neural/encoder.cc, src/chess/types.h):
  * 1858 list = 1792 queen/knight-like from-to moves + 66 q/r/b promotions.
  * Knight promotion has NO suffix: it uses the plain from-to index.
  * Castling is stored as king-takes-rook (e1h1 / e1a1).
  * Canonical input formats (>=3) store moves under a board transform.
Because the last two need board context, `lc0_to_ours` takes the piece on the
from-square into account.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

POLICY_SIZE = 4096 + 96
PROMO_BASE = 4096
PROMO_PIECES = "qrbn"

LC0_MOVES: list[str] = Path(__file__).with_name("lc0_moves.txt").read_text().split()
assert len(LC0_MOVES) == 1858, len(LC0_MOVES)

FLIP, MIRROR, TRANSPOSE = 1, 2, 4  # lc0 transform bits


def sq(name: str) -> int:
    return (ord(name[0]) - 97) + 8 * (int(name[1]) - 1)


def sq_name(s: int) -> str:
    return "abcdefgh"[s % 8] + str(s // 8 + 1)


def promo_index(frm: int, to: int, piece: str) -> int:
    ff, tf = frm % 8, to % 8
    assert frm // 8 == 6 and to // 8 == 7 and abs(tf - ff) <= 1
    return PROMO_BASE + (ff * 3 + (tf - ff + 1)) * 4 + PROMO_PIECES.index(piece)


def ours_to_uci(idx: int) -> str:
    """Our policy index -> UCI string in the side-to-move frame."""
    if idx < PROMO_BASE:
        return sq_name(idx // 64) + sq_name(idx % 64)
    k = idx - PROMO_BASE
    piece, k = PROMO_PIECES[k % 4], k // 4
    ff, d = k // 3, k % 3
    tf = ff + d - 1
    return sq_name(48 + ff) + sq_name(56 + tf) + piece


def uci_to_ours(uci: str) -> int:
    """UCI string in the side-to-move frame (castling as king-two-squares)."""
    frm, to = sq(uci[:2]), sq(uci[2:4])
    if len(uci) == 5:
        return promo_index(frm, to, uci[4])
    return frm * 64 + to


def plane_transform(s: int, t: int) -> int:
    """Forward transform lc0 applies to input planes: flip (files), then
    mirror (ranks), then transpose (swap file/rank)."""
    f, r = s % 8, s // 8
    if t & FLIP:
        f = 7 - f
    if t & MIRROR:
        r = 7 - r
    if t & TRANSPOSE:
        f, r = r, f
    return r * 8 + f


def plane_untransform(s: int, t: int) -> int:
    """Exact inverse of plane_transform."""
    f, r = s % 8, s // 8
    if t & TRANSPOSE:
        f, r = r, f
    if t & MIRROR:
        r = 7 - r
    if t & FLIP:
        f = 7 - f
    return r * 8 + f


@lru_cache(maxsize=None)
def lc0_table(t: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For transform t: arrays over the 1858 lc0 indices of
    (from_sq, to_sq, promo) in the UNtransformed frame. promo: 0 none, 1 q, 2 r, 3 b."""
    frm = np.empty(1858, np.int16)
    to = np.empty(1858, np.int16)
    pr = np.zeros(1858, np.int8)
    for i, m in enumerate(LC0_MOVES):
        a, b = sq(m[:2]), sq(m[2:4])
        if t:
            a, b = plane_untransform(a, t), plane_untransform(b, t)
        frm[i], to[i] = a, b
        if len(m) == 5:
            pr[i] = "qrb".index(m[4]) + 1
    return frm, to, pr


def lc0_to_ours(lc0_idx: np.ndarray, t: int, king_bb: int, pawn_bb: int) -> np.ndarray:
    """Vectorised map of lc0 indices (one position) to our policy indices.

    king_bb / pawn_bb: side-to-move king / pawn bitboards (LSB = a1) in the
    untransformed side-to-move frame, used to resolve castling and knight promos.
    """
    frm_t, to_t, pr_t = lc0_table(t)
    frm = frm_t[lc0_idx].astype(np.int64)
    to = to_t[lc0_idx].astype(np.int64)
    pr = pr_t[lc0_idx]
    out = frm * 64 + to

    from_is_king = ((np.uint64(king_bb) >> frm.astype(np.uint64)) & np.uint64(1)).astype(bool)
    castle = from_is_king & (np.abs(to % 8 - frm % 8) > 1) & (frm // 8 == to // 8)
    if castle.any():
        # king-takes-rook -> king two squares toward the rook (standard chess)
        kingside = to % 8 > frm % 8
        new_to = np.where(kingside, frm + 2, frm - 2)
        out = np.where(castle, frm * 64 + new_to, out)

    from_is_pawn = ((np.uint64(pawn_bb) >> frm.astype(np.uint64)) & np.uint64(1)).astype(bool)
    is_promo_sq = (frm // 8 == 6) & (to // 8 == 7) & (np.abs(to % 8 - frm % 8) <= 1)
    promo_any = is_promo_sq & (from_is_pawn | (pr > 0))
    if promo_any.any():
        piece = np.where(pr > 0, pr - 1, 3)  # plain index with pawn = knight promo
        ff, tf = frm % 8, to % 8
        pidx = PROMO_BASE + (ff * 3 + (tf - ff + 1)) * 4 + piece
        out = np.where(promo_any, pidx, out)
    return out


def ours_to_lc0_uci(idx: int) -> str:
    """Our index -> the lc0 move string (untransformed), castling NOT converted.
    Used for round-trip testing of the static table."""
    u = ours_to_uci(idx)
    if len(u) == 5 and u[4] == "n":
        return u[:4]
    return u
