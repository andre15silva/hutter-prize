#!/usr/bin/env python3
"""Slot 45 M2: hindsight bound for the final mixer, on the wide per-bit dump (l1_dump.h, L1_DUMP_WIDE, 96 B/bit).

m2_mixer.py BITS.bin OUT.json [--from POS] [--to POS] [--stride K] [--four]
Uses transformer-live bits whose final-mixer row is fresh (not adaptive-depth skipped / forced). Costs are exact code
lengths (bits) of the true bit. Online references: m1raw (final mixer + Bayes term) and the coder's final probability.
Fits (pre-registered 2026-11-24): H1 global logistic over the 24 inputs + bias; H2 32 weight sets (bit position x
|m1raw| bucket); H3 MLP (24 inputs + bit-position one-hot -> 32 ReLU -> logit, plus a linear skip); each in-sample
(fit = test = whole slice) and 2-fold cross-fitted (alternating 1-MB blocks of stream position). Hf: the same three
with the coder's final logit as one more input, against the final's cost (residual over the deployed end chain).
--four: slot 17's 24-B records (final, tf, fxcm, ppmd only): H1/H2/H3 on [final, tf, fx, pp] against final.
"""
import argparse
import json
import math
import time

import numpy as np
import torch

LN2 = math.log(2)
WIDE = np.dtype([('pos', '<u4'), ('ctx', 'u1'), ('bit', 'u1'), ('live', 'u1'), ('fl', 'u1'),
                 ('fin', '<f4'), ('m1', '<f4'), ('ppred', '<f4'), ('pbitl', '<f4'), ('pfloor', '<f4'),
                 ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4'), ('bz', '<f4'), ('row', '<i2', (24,)), ('pad', '<u4')])
FOUR = np.dtype([('pos', '<u4'), ('ctx', 'u1'), ('bit', 'u1'), ('live', 'u1'), ('z', 'u1'),
                 ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])


def cost_bits(z, y):
    """sum of -log2 P(y) for logits z (P(1) = sigmoid z)"""
    s = (2 * y - 1) * z
    return float(torch.nn.functional.softplus(-s).double().sum() / LN2)


def bitpos(ctx):
    c = ctx.astype(np.int64) | 1
    return (np.floor(np.log2(c))).astype(np.int64)          # 0..7 = bits already known in the byte


def load(a):
    t0 = time.time()
    d = np.memmap(a.bits, FOUR if a.four else WIDE, mode="r")
    n = len(d)
    keep_rows = []
    CH = 10_000_000
    for s in range(0, n, CH):
        r = np.array(d[s:s + CH])
        m = (r["live"] == 1) & (r["pos"] >= a.frm) & (r["pos"] < a.to)
        if not a.four:
            m &= (r["fl"] & 8) > 0
        idx = np.nonzero(m)[0]
        if a.stride > 1:
            idx = idx[::a.stride]
        keep_rows.append(r[idx])
    r = np.concatenate(keep_rows)
    print("loaded %d of %d records in %.0f s" % (len(r), n, time.time() - t0), flush=True)
    return r


def features(r, four, with_fin):
    if four:
        cols = [r["fin"], r["tf"], r["fx"], r["pp"]]
        X = np.stack(cols, 1).astype(np.float32)
    else:
        X = r["row"].astype(np.float32) / 2048.0
        if with_fin:
            X = np.concatenate([X, r["fin"][:, None].astype(np.float32)], 1)
    return torch.from_numpy(np.ascontiguousarray(X))


def set_index(r, four):
    bp = bitpos(r["ctx"])
    ref = np.abs(r["fin"] if four else r["m1"])
    bk = np.digitize(ref, [1.0, 2.5, 5.0])
    return torch.from_numpy(bp * 4 + bk)


def fit_sets(X, y, S, nsets, iters=60):
    """logistic regression per weight set (nsets x (d+1)), full-batch L-BFGS"""
    d = X.shape[1]
    W = torch.zeros(nsets, d + 1, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([W], lr=1, max_iter=iters, history_size=20, line_search_fn="strong_wolfe")
    ys = 2 * y - 1

    def closure():
        opt.zero_grad()
        tot = 0.0
        for s0 in range(0, len(y), 20_000_000):
            sl = slice(s0, s0 + 20_000_000)
            w = W[S[sl]]
            z = (X[sl] * w[:, :d]).sum(1) + w[:, d]
            loss = torch.nn.functional.softplus(-ys[sl] * z).sum() / len(y)
            loss.backward()
            tot += float(loss.detach())
        return torch.tensor(tot)
    opt.step(closure)
    return W.detach()


def apply_sets(W, X, S):
    d = X.shape[1]
    out = torch.empty(len(X))
    for s0 in range(0, len(X), 20_000_000):
        sl = slice(s0, s0 + 20_000_000)
        w = W[S[sl]]
        out[sl] = (X[sl] * w[:, :d]).sum(1) + w[:, d]
    return out


class MLP(torch.nn.Module):
    """residual on top of a fixed H1 logit: z = z_H1 + o(relu(h([x, onehot(bitpos)]))), o zero-initialised"""
    def __init__(self, d):
        super().__init__()
        self.h = torch.nn.Linear(d + 8, 32)
        self.o = torch.nn.Linear(32, 1)
        torch.nn.init.zeros_(self.o.weight); torch.nn.init.zeros_(self.o.bias)

    def forward(self, x, bp, z0):
        e = torch.nn.functional.one_hot(bp, 8).float()
        u = torch.cat([x, e], 1)
        return z0 + self.o(torch.relu(self.h(u))).squeeze(1)


def fit_mlp(X, y, BP, Z0, epochs=3, seed=0):
    torch.manual_seed(seed)
    m = MLP(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    n = len(y)
    B = 65536
    steps = epochs * max(n // B, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ys = 2 * y - 1
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(max(n // B, 1)):
            idx = perm[i * B:(i + 1) * B]
            z = m(X[idx], BP[idx], Z0[idx])
            loss = torch.nn.functional.softplus(-ys[idx] * z).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m


@torch.no_grad()
def apply_mlp(m, X, BP, Z0):
    out = torch.empty(len(X))
    for s0 in range(0, len(X), 5_000_000):
        sl = slice(s0, s0 + 5_000_000)
        out[sl] = m(X[sl], BP[sl], Z0[sl])
    return out


FITN = 30_000_000   # fits use at most this many rows (uniform random subset of the fitting set); costs use all rows


def sub(mask_or_none, n, seed=1):
    idx = torch.arange(n) if mask_or_none is None else torch.nonzero(mask_or_none).squeeze(1)
    if len(idx) > FITN:
        g = torch.Generator().manual_seed(seed)
        idx = idx[torch.randperm(len(idx), generator=g)[:FITN]]
    return idx


def run_family(name, X, y, S, BP, fold, ref_cost, res):
    nb = len(y)
    out = {}
    ia = sub(None, nb)
    # in-sample
    for kind in ("H1", "H2", "H3"):
        t0 = time.time()
        Z0 = torch.zeros_like(S)
        if kind == "H1":
            W = fit_sets(X[ia], y[ia], Z0[ia], 1); z = apply_sets(W, X, Z0); k = X.shape[1] + 1
        elif kind == "H2":
            W = fit_sets(X[ia], y[ia], S[ia], 32); z = apply_sets(W, X, S); k = 32 * (X.shape[1] + 1)
        else:
            W = fit_sets(X[ia], y[ia], Z0[ia], 1)
            m = fit_mlp(X[ia], y[ia], BP[ia], apply_sets(W, X[ia], Z0[ia])); z = apply_mlp(m, X, BP, apply_sets(W, X, Z0))
            k = sum(p.numel() for p in m.parameters()) + X.shape[1] + 1
        c_in = cost_bits(z, y)
        # cross-fitted
        c_cf = 0.0
        for f in (0, 1):
            tr, te = sub(fold != f, nb, seed=2 + f), fold == f
            if kind == "H1":
                Z0 = torch.zeros_like(S)
                W = fit_sets(X[tr], y[tr], Z0[tr], 1); z = apply_sets(W, X[te], Z0[te])
            elif kind == "H2":
                W = fit_sets(X[tr], y[tr], S[tr], 32); z = apply_sets(W, X[te], S[te])
            else:
                Z0 = torch.zeros_like(S)
                W = fit_sets(X[tr], y[tr], Z0[tr], 1)
                m = fit_mlp(X[tr], y[tr], BP[tr], apply_sets(W, X[tr], Z0[tr]))
                z = apply_mlp(m, X[te], BP[te], apply_sets(W, X[te], Z0[te]))
            c_cf += cost_bits(z, y[te])
        floor_bits = k / 2 / LN2
        out[kind] = {"params": int(k), "insample_bits": c_in, "crossfit_bits": c_cf, "noise_floor_bits": floor_bits,
                     "gain_insample_pct": 100 * (ref_cost - c_in - floor_bits) / ref_cost,
                     "gain_crossfit_pct": 100 * (ref_cost - c_cf) / ref_cost, "s": time.time() - t0}
        print("%s %s: ref %.0f bits; in-sample %.0f (%.4f %%), cross-fitted %.0f (%.4f %%), k %d, %.0f s" % (
            name, kind, ref_cost, c_in, out[kind]["gain_insample_pct"], c_cf, out[kind]["gain_crossfit_pct"], k,
            out[kind]["s"]), flush=True)
    res[name] = out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bits"); ap.add_argument("out")
    ap.add_argument("--from", dest="frm", type=int, default=0); ap.add_argument("--to", type=int, default=2**32 - 1)
    ap.add_argument("--stride", type=int, default=1); ap.add_argument("--four", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    r = load(a)
    y = torch.from_numpy(r["bit"].astype(np.float32))
    BP = torch.from_numpy(bitpos(r["ctx"]))
    S = set_index(r, a.four)
    fold = torch.from_numpy(((r["pos"].astype(np.int64) // 1_000_000) % 2).astype(np.int64))
    res = {"n_bits": int(len(r)), "span": [int(r["pos"].min()), int(r["pos"].max())], "args": vars(a)}
    stages = ["fin"] if a.four else ["m1", "ppred", "pbitl", "pfloor", "fin", "tf", "fx", "pp"]
    res["online_bits"] = {k: cost_bits(torch.from_numpy(r[k].astype(np.float32)), y) for k in stages}
    if not a.four:
        res["online_bits"]["row_tf_col21"] = cost_bits(torch.from_numpy(r["row"][:, 21].astype(np.float32) / 2048), y)
    print(json.dumps(res["online_bits"]), flush=True)
    if a.four:
        run_family("four_vs_final", features(r, True, False), y, S, BP, fold, res["online_bits"]["fin"], res)
    else:
        run_family("row24_vs_m1raw", features(r, False, False), y, S, BP, fold, res["online_bits"]["m1"], res)
        run_family("row24+final_vs_final", features(r, False, True), y, S, BP, fold, res["online_bits"]["fin"], res)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
