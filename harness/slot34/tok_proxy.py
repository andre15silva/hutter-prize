"""Slot 34 CPU gate: does a multi-byte transformer unit beat today's one-row-per-byte unit at equal parameters?

Data: the real coder stream of the C40 package (ppmd-bytes.uint8, 208-symbol set) and its real per-byte PPMd prior
(ppmd-probs.float16; p[i] predicts byte i+1). Non-overlapping windows of T+1 bytes; targets are bytes 1..T of each
window, identical in both arms, so total in-sample bits compare directly.

Arms
  B  : one row per byte (today's unit). x = E[b] + Pemb(prior of the next byte); causal transformer; head + prior-logit mix.
  U1 : one global row per unit, unit = one dictionary code (lead 0x80-0xCF: 1 byte; lead >= 0xD0: 2 bytes, 3 if the
       second byte is >= 0xD0) or any other single byte (escape 0x0C and its escaped byte are separate units, as in B).
       Global row g reads unit g-1 (row 0 = BOS): x = E[b1] + g2*E[b2] + g3*E[b3] + Pemb(prior of unit g's first byte).
       The first byte of unit g is predicted from row g exactly as in B. Continuation bytes of unit g are predicted by a
       local head: z = h_g + l1*E[b1] (+ l2*E[b2]) + Pemb(prior of this byte); z += MLP_loc(rms z); same output head and
       prior-logit mix. The per-byte PPMd prior is kept for every byte (the coder runs PPMd per byte anyway).
       Body MLP width is reduced so total parameters match B (within 1 %).
Every byte gets an exact conditional distribution (codes are prefix-free and the segmentation is causal), which is
what the CM coder needs (Tf1Engine::Step contract).
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

W = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/neif2-c40/"
V = 208


def rms(x):
    return F.rms_norm(x, (x.size(-1),))


def segment(raw):
    """raw: byte values of one window (T+1). Returns kpos (1..3 position inside the unit) and unit id per byte.
    Causal: whether byte i continues a unit depends only on bytes < i."""
    n = len(raw)
    kpos = np.ones(n, np.int64)
    rl = raw.tolist()
    i = 0
    while i < n:
        x = rl[i]
        if x == 0x0C:            # escape + escaped byte: two separate units
            i += 2
            continue
        if x >= 0xD0:            # 2- or 3-byte code
            if i + 1 < n:
                kpos[i + 1] = 2
                if rl[i + 1] >= 0xD0 and i + 2 < n:
                    kpos[i + 2] = 3
                    i += 3
                    continue
                i += 2
                continue
        i += 1
    uid = np.cumsum(kpos == 1) - 1
    return kpos, uid


class Block(nn.Module):
    def __init__(self, d, m, H, T):
        super().__init__()
        self.H = H
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, m, bias=False)
        self.dn = nn.Linear(m, d, bias=False)
        dh = d // H
        theta = 1.0 / (10000 ** (torch.arange(0, dh // 2) / (dh // 2)))
        pos = torch.arange(T + 2)[:, None] * theta[None]
        self.register_buffer("cos", pos.cos(), persistent=False)
        self.register_buffer("sin", pos.sin(), persistent=False)

    def rope(self, x):  # x [B,H,T,dh]
        T = x.size(2)
        c, s = self.cos[:T], self.sin[:T]
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(rms(x)).view(B, T, 3, self.H, D // self.H).permute(2, 0, 3, 1, 4)
        q, k = self.rope(rms(q)), self.rope(rms(k))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + self.o(y)
        return x + self.dn(F.relu(self.up(rms(x))).square())


class Model(nn.Module):
    def __init__(self, a, m):
        super().__init__()
        d = a.d
        self.arm = a.arm
        self.E = nn.Embedding(V, d)
        self.pemb = nn.Linear(V, d, bias=False)
        self.blocks = nn.ModuleList([Block(d, m, a.H, a.T) for _ in range(a.L)])
        self.head = nn.Linear(d, V, bias=False)
        self.mixhead = nn.Linear(d, 1, bias=False)
        nn.init.zeros_(self.mixhead.weight)
        if a.arm == "U1":
            self.bos = nn.Parameter(torch.zeros(d))
            self.g = nn.Parameter(torch.ones(4, d))       # g2, g3 (global unit embedding), l1, l2 (local)
            self.loc = nn.ModuleList()
            for _ in range(a.loc_layers):
                up = nn.Linear(d, a.mloc, bias=False)
                dn = nn.Linear(a.mloc, d, bias=False)
                nn.init.zeros_(dn.weight)
                self.loc.append(nn.ModuleList([up, dn]))

    def out(self, x, pri):
        x = rms(x)
        lg = 15.0 * torch.tanh(self.head(x) / 15.0)
        w = F.softplus(self.mixhead(x) + 0.5413248546129181)
        return lg + w * pri

    def body(self, x):
        for b in self.blocks:
            x = b(x)
        return x

    def forward(self, bt):
        if self.arm == "B":
            x = self.E(bt["tok"]) + self.pemb(bt["pri"])
            return self.out(self.body(x), bt["pri"])
        E = self.E
        # global rows
        gb = bt["gb"]                                   # [B,G,3], -1 = none
        e = lambda ids: E(ids.clamp(min=0)) * (ids >= 0).unsqueeze(-1)
        xg = e(gb[..., 0]) + self.g[0] * e(gb[..., 1]) + self.g[1] * e(gb[..., 2]) + self.pemb(bt["gpri"])
        isbos = bt["gbos"].unsqueeze(-1)
        xg = torch.where(isbos, self.bos.expand_as(xg), xg)
        hg = self.body(xg)                              # [B,G,d]
        # per target byte
        h = torch.gather(hg, 1, bt["row"].unsqueeze(-1).expand(-1, -1, hg.size(-1)))   # [B,T,d]
        lb = bt["lb"]                                   # [B,T,2] local bytes (-1 = none)
        cont = (lb[..., 0] >= 0).unsqueeze(-1)
        z = h + self.g[2] * e(lb[..., 0]) + self.g[3] * e(lb[..., 1]) + cont * self.pemb(bt["pri"])
        for up, dn in self.loc:
            z = z + cont * dn(F.relu(up(rms(z))).square())
        return self.out(z, bt["pri"])


def build(a):
    b = np.fromfile(W + "priors/ppmd-bytes.uint8", dtype=np.uint8)
    p = np.memmap(W + "priors/ppmd-probs.float16", dtype=np.float16, mode="r").reshape(-1, V)
    bm = np.unpackbits(np.fromfile(W + "pkg/vocab-bitmap.u8", np.uint8), bitorder="little").astype(bool)
    used = np.nonzero(bm)[0]
    assert len(used) == V
    T = a.T
    nw = a.ntok // T
    s = a.start
    wins = np.lib.stride_tricks.sliding_window_view(b[s:s + nw * T + 1], T + 1)[::T][:nw]   # [nw, T+1]
    tok = torch.from_numpy(wins[:, :T].astype(np.int64))
    tgt = torch.from_numpy(wins[:, 1:].astype(np.int64))
    lp = np.log(np.maximum(p[s:s + nw * T].astype(np.float32), 1e-30)).clip(min=a.cap)
    lp -= lp.mean(-1, keepdims=True)
    pri = torch.from_numpy(lp).view(nw, T, V)
    d = {"tok": tok, "tgt": tgt, "pri": pri}
    raw = used[wins]
    G = []
    segs = []
    for w in range(nw):
        kpos, uid = segment(raw[w])
        segs.append((kpos, uid))
        G.append(uid[-1] + 1)
    Gm = int(max(G))
    d["cont"] = torch.from_numpy(np.stack([k[1:] > 1 for k, _ in segs]))      # target is a code continuation byte
    nunits = float(np.mean(G))
    d["stats"] = {"rows_per_window_B": T, "units_per_window_U1": nunits, "row_ratio": nunits / (T + 1),
                  "G_max": Gm, "cont_frac": float(np.mean([(k[1:] > 1).mean() for k, _ in segs]))}
    if a.arm == "U1":
        gb = np.full((nw, Gm, 3), -1, np.int64)
        gbos = np.zeros((nw, Gm), bool)
        gpi = np.full((nw, Gm), -1, np.int64)      # index t into pri of the prior for unit g's first byte
        row = np.zeros((nw, T), np.int64)
        lb = np.full((nw, T, 2), -1, np.int64)
        ids = wins
        for w in range(nw):
            kpos, uid = segs[w]
            U = uid[-1] + 1
            starts = np.nonzero(kpos == 1)[0]
            gbos[w, 0] = True
            for i in range(T + 1):                 # unit uid[i] is read by row uid[i]+1
                r = uid[i] + 1
                if r < Gm:
                    gb[w, r, kpos[i] - 1] = ids[w, i]
            for g in range(1, U):                  # row g predicts the first byte of unit g (byte starts[g])
                gpi[w, g] = starts[g] - 1
            for t in range(T):                     # target = byte t+1
                j = kpos[t + 1]
                row[w, t] = uid[t + 1]
                if j >= 2:
                    st = starts[uid[t + 1]]
                    lb[w, t, 0] = ids[w, st]
                    if j == 3:
                        lb[w, t, 1] = ids[w, st + 1]
        gp = torch.zeros(nw, Gm, V)
        m = torch.from_numpy(gpi >= 0)
        gidx = torch.from_numpy(gpi.clip(min=0))
        gp = torch.gather(pri, 1, gidx.unsqueeze(-1).expand(-1, -1, V)) * m.unsqueeze(-1)
        d.update(gb=torch.from_numpy(gb), gbos=torch.from_numpy(gbos), gpri=gp, row=torch.from_numpy(row),
                 lb=torch.from_numpy(lb))
    return d


def batch(d, idx):
    keys = ["tok", "pri"] + (["gb", "gbos", "gpri", "row", "lb"] if "gb" in d else [])
    return {k: d[k][idx] for k in keys}


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def make_model(a):
    """B: body MLP width a.m. U1: largest m' <= a.m with params(U1) <= params(B)."""
    torch.manual_seed(a.seed)
    if a.arm == "B":
        return Model(a, a.m), a.m
    import copy
    b = copy.copy(a)
    b.arm = "B"
    target = n_params(Model(b, a.m))
    m = a.m
    while m > 8:
        torch.manual_seed(a.seed)
        mdl = Model(a, m)
        if n_params(mdl) <= target:
            return mdl, m
        m -= 1
    raise RuntimeError


def leak_test(a, d, model):
    """perturb input byte k of window 0; targets t < k-1 must not change"""
    model.eval()
    idx = torch.tensor([0])
    with torch.no_grad():
        lp0 = F.log_softmax(model(batch(d, idx)), -1).gather(-1, d["tgt"][idx].unsqueeze(-1))[0, :, 0]
    print("leak test: reference computed", flush=True)
    return lp0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["B", "U1"], required=True)
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--m", type=int, default=256)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--H", type=int, default=2)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--mloc", type=int, default=64)
    ap.add_argument("--loc_layers", type=int, default=1)
    ap.add_argument("--ntok", type=int, default=1_000_000)
    ap.add_argument("--start", type=int, default=16_000_000)
    ap.add_argument("--cap", type=float, default=-16.0)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--selftest", type=int, default=0)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    d = build(a)
    print("data", json.dumps(d["stats"]), f"{time.time() - t0:.0f}s", flush=True)
    model, m_used = make_model(a)
    npar = n_params(model)
    print(f"arm {a.arm} params {npar} body m {m_used}", flush=True)
    if a.selftest:
        # causality: perturb byte k in window 0, check every target t < k-1 unchanged
        model.eval()
        a2 = argparse.Namespace(**vars(a))
        rng = np.random.default_rng(0)
        worst = 0.0
        after = 0.0
        with torch.no_grad():
            ref = F.log_softmax(model(batch(d, torch.tensor([0]))), -1)[0]
            raw_ids = torch.cat([d["tok"][0], d["tgt"][0, -1:]]).numpy().copy()
            for k in rng.integers(5, a.T - 5, 6):
                for newv in rng.integers(0, V, 3):
                    ids = raw_ids.copy()
                    ids[k] = newv
                    dd = rebuild_one(a, ids, d["pri"][0])
                    lp = F.log_softmax(model(dd), -1)[0]
                    diff = (lp[:k - 1] - ref[:k - 1]).abs().max().item()
                    after = max(after, (lp[k:] - ref[k:]).abs().max().item())
                    worst = max(worst, diff)
        print(f"selftest causality: max |dlogp| on targets before the perturbed byte = {worst:.3e}; after it (must be > 0) = {after:.3e}", flush=True)
        return
    torch.manual_seed(a.seed)
    nw = d["tok"].size(0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    spe = nw // a.bs
    total = spe * a.epochs
    warm = max(1, int(0.02 * total))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        pr = (s - warm) / max(1, total - warm)
        return a.lr * (0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * pr)))

    gen = torch.Generator().manual_seed(1000 + a.seed)
    step = 0
    log = []
    model.train()
    for ep in range(a.epochs):
        perm = torch.randperm(nw, generator=gen)
        tl = 0.0
        for i in range(spe):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step)
            loss = F.cross_entropy(model(batch(d, idx)).reshape(-1, V), d["tgt"][idx].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
            step += 1
            if a.max_steps and step >= a.max_steps:
                el = time.time() - t0
                print(f"timing: {step} steps {el:.1f}s -> {step * a.bs * a.T / el:.0f} bytes/s loss "
                      f"{tl / (i + 1) / math.log(2):.4f}", flush=True)
                return
        rec = {"epoch": ep + 1, "train_bits": tl / spe / math.log(2), "elapsed": time.time() - t0}
        log.append(rec)
        print(json.dumps(rec), flush=True)
    model.eval()
    tot = 0.0
    tot_cont = 0.0
    n_cont = 0
    with torch.no_grad():
        for i in range(0, nw, 32):
            idx = torch.arange(i, min(nw, i + 32))
            ce = F.cross_entropy(model(batch(d, idx)).reshape(-1, V), d["tgt"][idx].reshape(-1), reduction="none")
            tot += ce.sum().item()
            if True:
                cm = d["cont"][idx].reshape(-1)
                tot_cont += ce[cm].sum().item()
                n_cont += int(cm.sum())
        cnt = d["tgt"].numel()
        ppmd = F.cross_entropy(d["pri"].reshape(-1, V), d["tgt"].reshape(-1), reduction="sum").item() / cnt
    res = {"args": vars(a), "params": npar, "m_used": m_used, "stats": d["stats"],
           "final_bits": tot / cnt / math.log(2), "total_bits": tot / math.log(2), "n_targets": cnt,
           "ppmd_bits": ppmd / math.log(2), "log": log, "elapsed": time.time() - t0}
    if n_cont:
        res["cont_bits_per_byte"] = tot_cont / n_cont / math.log(2)
        res["n_cont"] = n_cont
    print("FINAL", json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"))


def rebuild_one(a, ids, pri_w):
    """one-window batch from explicit ids (T+1) and its prior rows [T,V] (for the causality selftest)"""
    bm = np.unpackbits(np.fromfile(W + "pkg/vocab-bitmap.u8", np.uint8), bitorder="little").astype(bool)
    used = np.nonzero(bm)[0]
    T = a.T
    out = {"tok": torch.from_numpy(ids[:T]).long()[None], "pri": pri_w[None]}
    if a.arm == "B":
        return out
    kpos, uid = segment(used[ids])
    U = uid[-1] + 1
    Gm = T + 1
    starts = np.nonzero(kpos == 1)[0]
    gb = np.full((1, Gm, 3), -1, np.int64)
    gbos = np.zeros((1, Gm), bool)
    gbos[0, 0] = True
    gpi = np.full((1, Gm), -1, np.int64)
    row = np.zeros((1, T), np.int64)
    lb = np.full((1, T, 2), -1, np.int64)
    for i in range(T + 1):
        r = uid[i] + 1
        if r < Gm:
            gb[0, r, kpos[i] - 1] = ids[i]
    for g in range(1, U):
        gpi[0, g] = starts[g] - 1
    for t in range(T):
        j = kpos[t + 1]
        row[0, t] = uid[t + 1]
        if j >= 2:
            st = starts[uid[t + 1]]
            lb[0, t, 0] = ids[st]
            if j == 3:
                lb[0, t, 1] = ids[st + 1]
    m = torch.from_numpy(gpi >= 0)
    gp = torch.gather(pri_w[None], 1, torch.from_numpy(gpi.clip(min=0)).unsqueeze(-1).expand(-1, -1, V)) * m.unsqueeze(-1)
    out.update(gb=torch.from_numpy(gb), gbos=torch.from_numpy(gbos), gpri=gp, row=torch.from_numpy(row),
               lb=torch.from_numpy(lb))
    return out


if __name__ == "__main__":
    main()
