"""KONGO Miniature: low-rank SVD factors of the official weights + learned-scale QAT + distillation.

compress  every weight matrix of the official target -> truncated SVD factors U (out x r), V (r x in);
          every vector (bias / LayerNorm) kept as is; per-factor-row log-scales for quantisation.
Trainer   distils the target (KL on legal moves + CE on the target's top move) through the quantised
          model, with the target run on fine-tuning positions only (as given, re-rated, puzzle-style).
          Adam, cosine schedule, everything in state().
export    integer codes + fp16 scales, lzma.   decode  -> official shapes (value head zeros, unscored).
"""
from __future__ import annotations

import json
import lzma
import math
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.model.chessformer import unpack_inputs
from src.train.losses import masked_log_softmax

DEF = {"lr": 6e-4, "warmup": 0.02, "lr_end": 0.03, "total_steps": 10000,
       "r_qkv": 16, "r_out": 12, "r_fc1": 16, "r_fc2": 16, "r_g1": 8, "r_g2": 8, "r_tmpl": 16,
       "r_pol": 32, "r_emb": 0, "bits": 3, "bits_pol": 4, "bits_emb": 4, "bits_vec": 6,
       "p_puzzle": 0.3, "p_rerate": 0.4, "top1_w": 0.5}


def _P(params):
    p = dict(DEF)
    for k, v in (params or {}).items():
        p[k] = v
    return p


def _rank_key(name):
    if name.startswith("value."):
        return "drop"
    if not name.endswith(".weight"):
        return None
    if ".qkv." in name:
        return "r_qkv"
    if ".out." in name:
        return "r_out"
    if ".gab.fc1." in name:
        return "r_g1"
    if ".gab.fc2." in name:
        return "r_g2"
    if name.startswith("blocks.") and ".fc1." in name:
        return "r_fc1"
    if name.startswith("blocks.") and ".fc2." in name:
        return "r_fc2"
    if name.startswith("template."):
        return "r_tmpl"
    if name in ("policy.q.weight", "policy.k.weight"):
        return "r_pol"
    if name == "embed.weight":
        return "r_emb"
    return None  # LayerNorm weights, promo weight: vectors / tiny


def _bits_for(name, P):
    if name.startswith("policy.") or name.startswith("embed."):
        return int(P["bits_pol"]) if name.startswith("policy.") else int(P["bits_emb"])
    return int(P["bits"])


# ------------------------------------------------------------------------------------------ quantisers
def _ste_round(x):
    return x + (torch.round(x) - x).detach()


def _h(x):
    return x + (x.half().float() - x).detach()


def _qmat(w, logs, bits, dim):
    """Symmetric quantiser, one learned scale per row (dim=0 entries) or column (dim=1)."""
    qm = 2 ** (bits - 1) - 1
    s = _h(logs.exp())
    s = s[:, None] if dim == 0 else s[None, :]
    return torch.clamp(_ste_round(w / s), -qm, qm) * s


def _qvec(x, logs, off, bits):
    qm = 2 ** (bits - 1) - 1
    s = _h(logs.exp())
    off = _h(off)
    return torch.clamp(_ste_round((x - off) / s), -qm, qm) * s + off


def _init_logs(w, bits, dim):
    qm = 2 ** (bits - 1) - 1
    rms = w.pow(2).mean(dim=1 - dim).sqrt().clamp_min(1e-8)
    return (2.2 * rms / qm).log()


# ------------------------------------------------------------------------------------------ compress
def compress(target_state: dict, model_config: dict, pool, seed: int, params: dict) -> dict:
    P = _P(params)
    w, kind = {}, {}
    for name in sorted(target_state):
        t = target_state[name].detach().double().cpu()
        rk = _rank_key(name)
        if rk == "drop":
            continue
        if rk is None or t.dim() == 1:
            # vector / tiny matrix: affine quantiser with learned scale and offset
            x = t.float().reshape(-1)
            bv = int(P["bits_vec"]) if t.dim() == 1 else int(P["bits_pol"])
            off = x.mean()
            qm = 2 ** (bv - 1) - 1
            s = ((x - off).abs().max().clamp_min(1e-6) / qm)
            w[name + "|x"] = x.clone()
            w[name + "|o"] = off.reshape(1).clone()
            w[name + "|s"] = s.log().reshape(1).clone()
            kind[name] = "v%d" % bv
            continue
        b = _bits_for(name, P)
        r = int(P[rk])
        out_f, in_f = t.shape
        if r <= 0 or r * (out_f + in_f) >= out_f * in_f:
            W = t.float()
            w[name + "|W"] = W.clone()
            w[name + "|s"] = _init_logs(W, b, 0)
            kind[name] = "f%d" % b
            continue
        u, s, vh = torch.linalg.svd(t, full_matrices=False)
        root = s[:r].sqrt()
        U = (u[:, :r] * root).float().contiguous()
        V = (root[:, None] * vh[:r]).float().contiguous()
        w[name + "|U"] = U
        w[name + "|V"] = V
        w[name + "|su"] = _init_logs(U, b, 1)
        w[name + "|sv"] = _init_logs(V, b, 0)
        kind[name] = "l%d" % b
    return {"config": dict(model_config), "kind": kind, "step": 0, "w": w,
            "m": {k: torch.zeros_like(v).bfloat16() for k, v in w.items()},
            "v": {k: torch.zeros_like(v).bfloat16() for k, v in w.items()}}


def _materialise(w, kind, quant=True):
    """-> dict official-name -> tensor (weights reconstructed, value head absent)."""
    out = {}
    for name, kd in kind.items():
        b = int(kd[1:])
        if kd[0] == "v":
            x, o, ls = w[name + "|x"], w[name + "|o"], w[name + "|s"]
            out[name] = _qvec(x, ls, o, b) if quant else x
        elif kd[0] == "f":
            W = w[name + "|W"]
            out[name] = _qmat(W, w[name + "|s"], b, 0) if quant else W
        else:
            U, V = w[name + "|U"], w[name + "|V"]
            if quant:
                U = _qmat(U, w[name + "|su"], b, 1)
                V = _qmat(V, w[name + "|sv"], b, 0)
            out[name] = (U, V)
    return out


def _lin(x, W, bias):
    if isinstance(W, tuple):
        U, V = W
        return F.linear(F.linear(x, V), U, bias)
    return F.linear(x, W, bias)


def _forward(m, planes, aux, elo, cfg):
    """Same maths as src.model.chessformer.Chessformer.forward (policy only), low-rank aware."""
    d, h = cfg["d_model"], cfg["n_heads"]
    dh = d // h
    x = unpack_inputs(planes, aux, elo)
    x = _lin(x, m["embed.weight"], m["embed.bias"])
    b, n, _ = x.shape
    tw, tb = m["template.proj.weight"], m["template.proj.bias"]
    for i in range(cfg["n_layers"]):
        p = "blocks.%d." % i
        y = F.layer_norm(x, (d,), m[p + "ln1.weight"], m[p + "ln1.bias"])
        z = y.mean(dim=1)
        z = F.layer_norm(F.gelu(_lin(z, m[p + "gab.fc1.weight"], m[p + "gab.fc1.bias"])),
                         (cfg["gab_d2"],), m[p + "gab.ln1.weight"], m[p + "gab.ln1.bias"])
        z = F.gelu(_lin(z, m[p + "gab.fc2.weight"], m[p + "gab.fc2.bias"])).view(b, h, cfg["gab_d3"])
        z = F.layer_norm(z, (cfg["gab_d3"],), m[p + "gab.ln2.weight"], m[p + "gab.ln2.bias"])
        bias = _lin(z, tw, tb).view(b, h, 64, 64)
        q, k, v = _lin(y, m[p + "qkv.weight"], m[p + "qkv.bias"]).view(b, n, 3, h, dh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))
        x = x + _lin(a.transpose(1, 2).reshape(b, n, d), m[p + "out.weight"], m[p + "out.bias"])
        y2 = F.layer_norm(x, (d,), m[p + "ln2.weight"], m[p + "ln2.bias"])
        x = x + _lin(F.gelu(_lin(y2, m[p + "fc1.weight"], m[p + "fc1.bias"])), m[p + "fc2.weight"], m[p + "fc2.bias"])
    x = F.layer_norm(x, (d,), m["ln_f.weight"], m["ln_f.bias"])
    qq = _lin(x, m["policy.q.weight"], m["policy.q.bias"])
    kk = _lin(x, m["policy.k.weight"], m["policy.k.bias"])
    ft = torch.matmul(qq, kk.transpose(1, 2)).mul(1.0 / math.sqrt(d)).flatten(1)
    pw = m["policy.promo.weight"]
    pw = pw.view(4, d) if pw.dim() == 1 else pw
    pb = F.linear(kk[:, 56:64], pw, m["policy.promo.bias"])
    return ft, pb


_PROMO = None


def _promo_idx(device):
    ft, tf_, pc = [], [], []
    for kk in range(96):
        piece, j = kk % 4, kk // 4
        ff, dlt = j // 3, j % 3
        tf = min(max(ff + dlt - 1, 0), 7)
        ft.append((48 + ff) * 64 + 56 + tf)
        tf_.append(tf)
        pc.append(piece)
    return (torch.tensor(ft, device=device), torch.tensor(tf_, device=device), torch.tensor(pc, device=device))


def _policy(m, planes, aux, elo, cfg, pidx):
    ft, pb = _forward(m, planes, aux, elo, cfg)
    promo = ft[:, pidx[0]] + pb[:, pidx[1], pidx[2]]
    return torch.cat([ft, promo], dim=1)


# ------------------------------------------------------------------------------------------ Trainer
class Trainer:
    def __init__(self, target, state: dict, params: dict, device: str):
        self.P = _P(params)
        self.target, self.device = target, device
        self.cfg, self.kind = dict(state["config"]), dict(state["kind"])
        self.step = int(state["step"])
        self.w = {k: v.to(device).float().clone().requires_grad_(True) for k, v in state["w"].items()}
        self.m = {k: v.to(device).float().clone() for k, v in state["m"].items()}
        self.v = {k: v.to(device).float().clone() for k, v in state["v"].items()}
        self.keys = sorted(self.w)
        self.pidx = _promo_idx(device)
        g = torch.Generator().manual_seed(12345)
        self.hw = torch.randint(1, 2 ** 40, (104 * 8 + 8 + 2,), generator=g, dtype=torch.int64).to(device)
        self.cache = {}  # memo of the (deterministic) target outputs per input; recomputed on replay
        self.cbuf = []

    def _lr(self):
        T = int(self.P["total_steps"])
        wu = max(1, int(float(self.P["warmup"]) * T))
        s = self.step + 1
        if s <= wu:
            return float(self.P["lr"]) * s / wu
        t = min(1.0, (s - wu) / max(1, T - wu))
        lo = float(self.P["lr_end"])
        return float(self.P["lr"]) * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * t)))

    def _inputs(self, batch):
        planes, aux, elo = batch["planes"], batch["aux"], batch["elo"].float()
        B = planes.shape[0]
        dev = planes.device
        u = torch.rand(B, 2, device="cpu").to(dev)
        puz = u[:, 0] < float(self.P["p_puzzle"])
        rer = (~puz) & (u[:, 1] < float(self.P["p_rerate"]))
        # puzzle style: current 12 piece planes copied into every history slot, repetition planes zero,
        # ratings 2400. Current position (planes 0-11) untouched.
        cur = planes[:, 0:12]
        pz = torch.zeros_like(planes)
        for hsl in range(8):
            pz[:, hsl * 13:hsl * 13 + 12] = cur
        planes = torch.where(puz[:, None, None], pz, planes)
        one = torch.ones_like(elo)
        # re-rated: both players at 1800 or 2200 (the hidden set is mostly rated 1600-2400)
        lvl = torch.floor(u[:, 1:2] / max(1e-6, float(self.P["p_rerate"])) * 2).clamp(0, 1) - 0.5
        elo = torch.where(puz[:, None], one, torch.where(rer[:, None], lvl * one, elo))
        return planes, aux, elo

    def _teacher(self, planes, aux, elo, legal):
        B = planes.shape[0]
        feats = torch.cat([planes.reshape(B, -1).long(), aux.long(), torch.round(elo * 1000).long()], 1)
        key = (feats * self.hw).sum(1).tolist()
        miss = [i for i, kk in enumerate(key) if kk not in self.cache]
        if miss:
            mi = torch.tensor(miss, device=planes.device)
            for c0 in range(0, len(miss), 128):
                mc = mi[c0:c0 + 128]
                with torch.no_grad():
                    tp, _ = self.target(planes[mc], aux[mc], elo[mc])
                    lp = masked_log_softmax(tp, legal[mc]).masked_fill(~legal[mc], -1e4).half().cpu()
                for j, i in enumerate(miss[c0:c0 + 128]):
                    self.cache[key[i]] = lp[j]
        return torch.stack([self.cache[kk] for kk in key]).to(planes.device).float()

    def train_step(self, batch: dict) -> float:
        P = self.P
        planes, aux, elo = self._inputs(batch)
        legal = batch["legal"]
        t_lp = self._teacher(planes, aux, elo, legal)
        m = _materialise(self.w, self.kind, True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            sp = _policy(m, planes, aux, elo, self.cfg, self.pidx)
        s_lp = masked_log_softmax(sp, legal)
        t_p = t_lp.exp().masked_fill(~legal, 0.0)
        kl = (t_p * (t_lp - s_lp).masked_fill(~legal, 0.0)).sum(-1).mean()
        ce = F.nll_loss(s_lp.masked_fill(~legal, -1e4), t_lp.argmax(-1))
        loss = kl + float(P["top1_w"]) * ce
        grads = torch.autograd.grad(loss, [self.w[k] for k in self.keys], allow_unused=True)
        lr = self._lr()
        b1, b2, eps = 0.9, 0.99, 1e-8
        t = self.step + 1
        with torch.no_grad():
            for k, g in zip(self.keys, grads):
                if g is None:
                    continue
                g = torch.nan_to_num(g)
                self.m[k].mul_(b1).add_(g, alpha=1 - b1)
                self.v[k].mul_(b2).addcmul_(g, g, value=1 - b2)
                self.m[k].copy_(self.m[k].bfloat16().float())
                self.v[k].copy_(self.v[k].bfloat16().float())
                mh = self.m[k] / (1 - b1 ** t)
                vh = self.v[k] / (1 - b2 ** t)
                lk = lr * (0.1 if (k.endswith("|s") or k.endswith("|su") or k.endswith("|sv") or k.endswith("|o")) else 1.0)
                self.w[k].sub_(lk * mh / (vh.sqrt() + eps))
        self.step += 1
        return float(loss.detach())

    def state(self) -> dict:
        return {"config": self.cfg, "kind": self.kind, "step": self.step,
                "w": {k: v.detach().cpu().clone() for k, v in self.w.items()},
                "m": {k: v.detach().cpu().bfloat16() for k, v in self.m.items()},
                "v": {k: v.detach().cpu().bfloat16() for k, v in self.v.items()}}


# ------------------------------------------------------------------------------------------ export / decode
def _codes(x, logs, bits, dim):
    qm = 2 ** (bits - 1) - 1
    s = logs.exp().half().float()
    s2 = s[:, None] if dim == 0 else s[None, :]
    return torch.clamp(torch.round(x / s2), -qm, qm).to(torch.int8), s.half()


def export(state: dict, out_dir: Path) -> None:
    w, kind = state["w"], state["kind"]
    head, blobs, sblobs = [], [], []
    with torch.no_grad():
        for name in sorted(kind):
            kd = kind[name]
            b = int(kd[1:])
            if kd[0] == "v":
                x, o, ls = w[name + "|x"].float(), w[name + "|o"].float(), w[name + "|s"].float()
                o16 = o.half().float()
                c, s = _codes(x - o16, ls, b, 0)
                blobs.append(c.numpy().tobytes())
                sblobs.append(torch.cat([s.reshape(1), o16.half()]).numpy().tobytes())
                head.append([name, "v", c.numel()])
            elif kd[0] == "f":
                c, s = _codes(w[name + "|W"].float(), w[name + "|s"].float(), b, 0)
                blobs.append(c.numpy().tobytes())
                sblobs.append(s.numpy().tobytes())
                head.append([name, "f", list(c.shape)])
            else:
                cu, su = _codes(w[name + "|U"].float(), w[name + "|su"].float(), b, 1)
                cv, sv = _codes(w[name + "|V"].float(), w[name + "|sv"].float(), b, 0)
                blobs.append(cu.numpy().tobytes())
                blobs.append(cv.numpy().tobytes())
                sblobs.append(su.numpy().tobytes() + sv.numpy().tobytes())
                head.append([name, "l", list(cu.shape), list(cv.shape)])
    hj = json.dumps({"c": state["config"], "h": head}, separators=(",", ":")).encode()
    raw = struct.pack("<I", len(hj)) + hj + b"".join(sblobs) + b"".join(blobs)
    data = lzma.compress(raw, format=lzma.FORMAT_RAW,
                         filters=[{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 0, "lp": 0, "pb": 0}])
    (Path(out_dir) / "m").write_bytes(data)


def decode(artifact_dir: Path) -> tuple[dict, dict]:
    raw = lzma.decompress((Path(artifact_dir) / "m").read_bytes(), format=lzma.FORMAT_RAW,
                          filters=[{"id": lzma.FILTER_LZMA2, "lc": 0, "lp": 0, "pb": 0}])
    n = struct.unpack("<I", raw[:4])[0]
    meta = json.loads(raw[4:4 + n].decode())
    cfg, head = meta["c"], meta["h"]
    pos = 4 + n
    scales = []
    for e in head:  # scale section first
        if e[1] == "v":
            k = 2
        elif e[1] == "f":
            k = e[2][0]
        else:
            k = e[2][1] + e[3][0]
        scales.append(torch.from_numpy(np.frombuffer(raw[pos:pos + 2 * k], dtype=np.float16).astype(np.float32)))
        pos += 2 * k

    def take(cnt):
        nonlocal pos
        a = torch.from_numpy(np.frombuffer(raw[pos:pos + cnt], dtype=np.int8).astype(np.float32))
        pos += cnt
        return a

    sd = {}
    for e, s in zip(head, scales):
        name = e[0]
        if e[1] == "v":
            sd[name] = take(e[2]) * s[0] + s[1]
        elif e[1] == "f":
            r, c = e[2]
            sd[name] = take(r * c).view(r, c) * s[:, None]
        else:
            (o, r), (_, i) = e[2], e[3]
            U = take(o * r).view(o, r) * s[:r][None, :]
            V = take(r * i).view(r, i) * s[r:][:, None]
            sd[name] = U @ V
    d = cfg["d_model"]
    vh = cfg["value_hidden"]
    shapes = {"policy.promo.weight": (4, d), "embed.weight": (d, cfg["in_channels"] + cfg["elo_inputs"]),
              "template.proj.weight": (4096, cfg["gab_d3"])}
    for k2, shp in shapes.items():
        if k2 in sd:
            sd[k2] = sd[k2].reshape(shp)
    sd["value.ln.weight"] = torch.zeros(d)
    sd["value.ln.bias"] = torch.zeros(d)
    sd["value.fc1.weight"] = torch.zeros(vh, d)
    sd["value.fc1.bias"] = torch.zeros(vh)
    sd["value.fc2.weight"] = torch.zeros(3, vh)
    sd["value.fc2.bias"] = torch.zeros(3)
    return cfg, {k: v.contiguous() for k, v in sd.items()}
