#!/usr/bin/env python3
"""fwsim.py <capture.npz> <strict.tch> <out.json> [--t0 N] [--warm F]: replay the coder's fast-weight head on CPU and
measure how much of a dynamic-evaluation gain survives next to it (slot 07).

The fast-weight head (compressor/src/tf1/opt/model_opt.cpp, fw_apply / fw_head / fw_update; after ex-girlfriend 1.0)
is the coder's existing online-adapted part: per read row, dx = sum_b dW_b[:, top-32 codes of MLP 12+b] h_b, a second
head on x + dx (rms_norm, int8 quantisation with the unembedding's activation scale, the int4 unembedding, softcap,
prior mixing), then after the token one NLMS step on dW with per-feature RMS preconditioning,
kappa_t = 1.5e-3 + 4.5e-3 / (1 + t / 8000). Replayed here in float64/float32 numpy from dyneval.py's capture (frozen
model, stream order); differences to the engine are float rounding order only (and the engine's lazy column steps,
which it states are arithmetically identical to immediate ones). dW starts at zero at the slice start (the engine's dW
is never reset; its state from earlier text is not available here): --warm excludes the first fraction of the slice
from the scores.

Additivity proxy: the coder mixes the main head and the fast-weight head (and much else) in its mixer. Here: the best
static linear mixture p = a p_main + (1-a) p_fw (a fitted on the slice, 1 parameter on millions of positions), for the
frozen main head and for every dyneval variant of the same slice (their log p(target) arrays have the same stream
order). Gain of a variant next to the fast-weight head = CE(mix(variant, fw)) - CE(mix(frozen, fw)).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import numpy as np
import torch

LN2 = math.log(2.0)


def softplus(z):
    return math.log1p(math.exp(-abs(z))) + max(z, 0.0)


def replay(cap, sd, t0, fb=0.999, topk=32):
    x_all = cap["x"].astype(np.float32)
    idx_all = cap["idx"].astype(np.int64)      # rows, 4, 32
    code_all = cap["code"].astype(np.float32)
    y_all = cap["y"].astype(np.int64)
    pr_all = cap["prior"].astype(np.float32)
    n = len(y_all)
    U = sd["unembedding.weight"].float().numpy()                     # V x D, on the int grid (q * bf16 row scale)
    s_un = float(sd["unembedding.quantize_activation.scale"].float().reshape(-1)[0])
    plm = sd["logit_mixing_head.weight"].float().numpy().reshape(-1)
    s_dn = [float(sd["blocks.%d.mlp.down.quantize_activation.scale" % l].float().reshape(-1)[0]) for l in (12, 13, 14, 15)]
    V, D = U.shape
    K, DM = 4, 1024
    dW = np.zeros((K, DM, D), np.float32)
    v = np.zeros((K, DM), np.float32)
    sq = np.zeros((K, DM), np.float32)
    msd = np.zeros(K, np.float32)
    lp = np.zeros(n, np.float64)
    t = t0
    for r in range(n):
        x = x_all[r]
        hs, ids = [], []
        dx = np.zeros(D, np.float32)
        for b in range(K):
            c = code_all[r, b]
            sel = c > 0
            i = idx_all[r, b][sel]
            h = c[sel] * s_dn[b]
            hs.append(h)
            ids.append(i)
            if len(i):
                dx += h @ dW[b, i]
        x2 = x + dx
        rms = math.sqrt(float(x2 @ x2) / D)
        xn = x2 / rms
        xq = np.clip(np.rint(xn / s_un), -128, 127) * s_un
        raw = U @ xq
        tc = np.tanh(raw / 15.0)
        lg = 15.0 * tc
        c = np.maximum(np.log(np.maximum(pr_all[r], 1.17549435e-38)), -12.0)
        w = softplus(float(plm @ xn) + 0.5413248546129181)
        lg = lg + w * (c - c.mean())
        m = lg.max()
        e = np.exp(lg - m)
        p = e / e.sum()
        y = y_all[r]
        lp[r] = math.log(max(float(p[y]), 1e-300))
        # update (fw_update)
        dl = p.copy()
        dl[y] -= 1.0
        dl *= (1.0 - tc * tc)
        gxn = U.T @ dl
        mm = float(gxn @ xn) / D
        gx = (gxn - xn * mm) / rms
        renew = (t % 16 == 0)
        v *= fb
        for b in range(K):
            if len(ids[b]):
                v[b, ids[b]] += (1.0 - fb) * hs[b] * hs[b]
        if renew:
            np.sqrt(v, out=sq)
            msd = sq.mean(1)
        kap = 1.5e-3 + 4.5e-3 / (1.0 + t / 8000.0)
        t += 1
        shs, hsh = [], 0.0
        for b in range(K):
            if len(ids[b]):
                sk = msd[b] / (np.sqrt(v[b, ids[b]]) + 1e-3 * msd[b] + 1e-12)
                sh = sk * hs[b]
                hsh += float(hs[b] @ sh)
            else:
                sh = np.zeros(0, np.float32)
            shs.append(sh)
        step = kap / (1.0 + hsh)
        for b in range(K):
            if len(ids[b]):
                dW[b, ids[b]] -= (step * shs[b])[:, None].astype(np.float32) * gx[None, :].astype(np.float32)
    return lp


def best_mix(lp_a, lp_b, grid=None):
    pa, pb = np.exp(lp_a), np.exp(lp_b)
    best = (float("inf"), None)
    for a in (grid if grid is not None else np.linspace(0, 1, 101)):
        ce = -np.log(a * pa + (1 - a) * pb).mean()
        if ce < best[0]:
            best = (ce, float(a))
    a0 = best[1]   # refine
    for a in np.clip(np.linspace(a0 - 0.01, a0 + 0.01, 41), 0, 1):
        ce = -np.log(a * pa + (1 - a) * pb).mean()
        if ce < best[0]:
            best = (ce, float(a))
    return best[0] / LN2, best[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("state")
    ap.add_argument("out")
    ap.add_argument("--t0", type=float, default=2e7, help="fast-weight updates before the slice (kappa schedule)")
    ap.add_argument("--warm", type=float, default=0.2, help="fraction of the slice excluded from scores")
    ap.add_argument("--rows", type=int, default=0, help="replay only the first N rows (test)")
    a = ap.parse_args()
    torch.set_num_threads(1)
    cap = dict(np.load(a.capture))
    if a.rows:
        cap = {k: v[: a.rows] for k, v in cap.items()}
    sd = torch.load(a.state, map_location="cpu", weights_only=True)
    t0 = time.time()
    cached = a.out.replace(".json", ".lpfw.npy")
    if os.path.exists(cached) and not a.rows:
        lp_fw = np.load(cached)            # replay done before: only the mixing analysis is redone
    else:
        lp_fw = replay(cap, sd, int(a.t0))
        np.save(cached, lp_fw)
    n = len(lp_fw)
    w0 = int(a.warm * n)
    lp_main = cap["lpy"].astype(np.float64)
    res = {"capture": a.capture, "rows": n, "warm_rows": w0, "replay_s": time.time() - t0,
           "ce_main": float(-lp_main[w0:].mean() / LN2), "ce_fw": float(-lp_fw[w0:].mean() / LN2)}
    res["mix_frozen"] = best_mix(lp_main[w0:], lp_fw[w0:])
    res["variants"] = {}
    sdir = os.path.dirname(a.capture)
    for f in sorted(glob.glob(os.path.join(sdir, "*.npz"))):
        if f.endswith(".capture.npz"):
            continue
        z = np.load(f)
        if "lpy" not in z or len(z["lpy"]) != n and not a.rows:
            continue
        lv = z["lpy"][:n].astype(np.float64)
        ce_v = float(-lv[w0:].mean() / LN2)
        mix_v = best_mix(lv[w0:], lp_fw[w0:])
        res["variants"][os.path.basename(f)[:-4]] = {
            "ce": ce_v, "dce_alone": ce_v - res["ce_main"], "mix": mix_v, "dce_mix": mix_v[0] - res["mix_frozen"][0]}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: res[k] for k in ("rows", "replay_s", "ce_main", "ce_fw", "mix_frozen")}))
    for k, r in res["variants"].items():
        print("%-28s dCE alone %+.6f  dCE next to fw (mix a=%.3f) %+.6f" % (k, r["dce_alone"], r["mix"][1], r["dce_mix"]))


if __name__ == "__main__":
    main()
