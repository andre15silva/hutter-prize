#!/usr/bin/env python3
"""ana31.py: how much does the gradient at the midpoint model tell about the magnitude-LSB of the int4 weights?

  ana31.py --cost cost.npz --mid 'mid_*.pt' [--true 'true_*.pt'] [--sizes 1,4,20] [--out report.json]

The choice bit: for |q| >= 2, hi = |q| odd within the pairs {2,3} {4,5} {6,7}.  The decoder knows sign(q), the pair,
everything the shipped coder's contexts know, and g = dL/dw at the midpoint model (summed over N tokens).
gm = g * sign(q) is the slope along |w|; the true point is on the side where the loss falls: predict hi iff gm < 0.

Coders (all sequential and adaptive in container order, so nothing is fitted on the bits it codes):
  base   : KT-style adaptive binary counts, context = (pair, width bucket of the shipped coder)
  +sign  : context x sign(gm)
  +mag   : context x sign(gm) x |gm|/s quartile within the tensor (quartile edges from the decoder-visible |gm|)
Savings = base - (+...), in bytes, against the shipped coder's whole int4 payload (exact per-weight costs).
"""
import argparse
import glob
import json
import math
import re

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--cost", required=True)
ap.add_argument("--mid", required=True)
ap.add_argument("--true", default=None)
ap.add_argument("--sizes", default="1,4,20")
ap.add_argument("--nq", type=int, default=6)
ap.add_argument("--out", default=None)
ap.add_argument("--only", default=None, help="analyse only the tensors whose name matches this regex")
ap.add_argument("--qfile", default=None, help="a shard 0 file holding q and s (default: the first mid shard)")
ap.add_argument("--kfac", default=None, help="glob of shards holding K-FAC factors (kfacA, kfacG)")
ap.add_argument("--alphas", default="0.001,0.01,0.1")
a = ap.parse_args()

z = np.load(a.cost)


def load(pattern):
    fs = sorted(glob.glob(pattern), key=lambda f: int(re.search(r"_(\d+)\.pt$", f).group(1)))
    return [torch.load(f, weights_only=False) for f in fs]


def gsum(shards, k):
    names = list(shards[0]["grad"].keys())
    g = {n: sum(s["grad"][n] for s in shards[:k]).numpy().astype(np.float64) for n in names}
    return g, sum(s["n_scored"] for s in shards[:k])


mids = load(a.mid)
trues = load(a.true) if a.true else None
_qs = torch.load(a.qfile, weights_only=False) if a.qfile else mids[0]
qd, sd = _qs["q"], _qs["s"]
names = [n for n in qd.keys() if not a.only or re.search(a.only, n)]

# map model names to container names and check the integers
cmap = {}
for n in names:
    base = n[: -len(".weight")] if n.endswith(".weight") else n
    cands = [k[2:] for k in z.files if k.startswith("q/") and k[2:].startswith(base + ".")]
    cands = [c for c in cands if c in (base + ".weight.q", base + ".q", base + ".weight")] or cands
    assert len(cands) == 1, (n, cands)
    qc = z["q/" + cands[0]].astype(np.int64)
    qm = qd[n].numpy().astype(np.int64)
    assert qc.shape == qm.shape and np.array_equal(qc, qm), "integers differ for " + n
    cmap[n] = cands[0]
print("integers of %d tensors equal to the container's" % len(names))


def kt_cost(ctx, bit, nctx):
    """sequential adaptive binary code, counts start at 0.4/0.4 (KT-like), no halving; bits per symbol"""
    c0 = np.full(nctx, 0.4)
    c1 = np.full(nctx, 0.4)
    out = np.empty(len(bit))
    # vectorised per context: cost depends only on the order within a context
    order = np.argsort(ctx, kind="stable")
    cs, bs = ctx[order], bit[order]
    starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    ends = np.r_[starts[1:], len(cs)]
    res = np.empty(len(cs))
    for s, e in zip(starts, ends):
        b = bs[s:e]
        n1 = np.cumsum(b) - b
        n0 = np.arange(e - s) - n1
        p1 = (n1 + 0.4) / (n0 + n1 + 0.8)
        res[s:e] = -np.log2(np.where(b == 1, p1, 1 - p1))
    out[order] = res
    return out


def family(n):
    f = re.sub(r"blocks\.\d+\.", "", n)
    return re.sub(r"\.weight$", "", f)


def analyse(g, label):
    rows = []
    allbits, allctx, allsg, allmq, allfam, allcost, allgood = [], [], [], [], [], [], []
    for n in names:
        q = qd[n].numpy().astype(np.int64)
        aq = np.abs(q)
        m = aq >= 2
        if not m.any():
            continue
        s = sd[n].numpy().astype(np.float64).reshape(-1, 1)
        gm = g[n] * np.sign(q)                     # slope along |w|
        bit = (aq % 2 == 1).astype(np.int64)       # hi of the pair
        pair = aq // 2 - 1                         # 0:{2,3} 1:{4,5} 2:{6,7}
        b = z["b/" + cmap[n]].astype(np.int64)
        sg = (gm < 0).astype(np.int64)             # predicts hi
        # |gm| in units of the row step, ranked within the tensor (decoder-visible, label-free)
        mag = np.abs(gm) * s
        mm = mag[m]
        edges = np.quantile(mm, np.linspace(0, 1, a.nq + 1)[1:-1]) if mm.size > 50 else np.array([])
        mq = np.searchsorted(edges, mag)
        allbits.append(bit[m]); allctx.append((pair * 24 + np.clip(b, 0, 23))[m]); allsg.append(sg[m]); allmq.append(mq[m])
        allfam.append(np.array([family(n)] * int(m.sum()))); allcost.append(z["c/" + cmap[n]][m])
        allgood.append((sg == bit)[m])
        rows.append((n, int(m.sum()), float((sg == bit)[m].mean())))
    bit = np.concatenate(allbits); ctx = np.concatenate(allctx); sg = np.concatenate(allsg); mq = np.concatenate(allmq)
    fam = np.concatenate(allfam); good = np.concatenate(allgood)
    nctx = 72
    c_base = kt_cost(ctx, bit, nctx)
    c_sign = kt_cost(ctx * 2 + sg, bit, nctx * 2)
    c_mag = kt_cost((ctx * 2 + sg) * a.nq + mq, bit, nctx * 2 * a.nq)
    # pair-only contexts with magnitude (fewer contexts, less learning cost)
    pair = ctx // 24
    c_pm = kt_cost((pair * 2 + sg) * a.nq + mq, bit, 6 * a.nq)
    res = {"label": label, "n_bits": int(bit.size), "agree": float(good.mean()),
           "agree_by_pair": {p: float(good[pair == i].mean()) for i, p in enumerate(["23", "45", "67"])},
           "base_B": float(c_base.sum() / 8), "sign_B": float(c_sign.sum() / 8), "mag_B": float(c_mag.sum() / 8),
           "pairmag_B": float(c_pm.sum() / 8)}
    res["save_sign_B"] = res["base_B"] - res["sign_B"]
    res["save_mag_B"] = res["base_B"] - res["mag_B"]
    fams = {}
    for f in sorted(set(fam)):
        k = fam == f
        fams[f] = {"n": int(k.sum()), "agree": float(good[k].mean()), "save_mag_B": float((c_base[k] - c_mag[k]).sum() / 8)}
    res["families"] = fams
    # agreement vs magnitude bin
    res["agree_by_magbin"] = [float(good[mq == i].mean()) for i in range(a.nq)]
    print("%s: %d bits, agree %.4f (pairs %s), base %.0f B, +sign %.0f B (save %.0f), +sign+|g| %.0f B (save %.0f), agree by |g| bin %s"
          % (label, bit.size, res["agree"], {k: round(v, 4) for k, v in res["agree_by_pair"].items()}, res["base_B"],
             res["sign_B"], res["save_sign_B"], res["mag_B"], res["save_mag_B"], [round(x, 3) for x in res["agree_by_magbin"]]),
          flush=True)
    return res


def precond(g, A, G, alpha, side):
    """K-FAC preconditioned gradient (G + aG)^-1 g (A + aA)^-1 per linear tensor; damping a = alpha * mean diag"""
    out = {}
    for n in names:
        if n not in A:
            out[n] = g[n]
            continue
        x = g[n]
        if side in ("A", "AG"):
            a_ = A[n] + alpha * np.trace(A[n]) / A[n].shape[0] * np.eye(A[n].shape[0])
            x = np.linalg.solve(a_, x.T).T
        if side in ("G", "AG"):
            g_ = G[n] + alpha * np.trace(G[n]) / G[n].shape[0] * np.eye(G[n].shape[0])
            x = np.linalg.solve(g_, x)
        out[n] = x
    return out


report = {"int4_payload_B": float(sum(np.nansum(z["c/" + cmap[n]]) for n in names) / 8)}
print("shipped coder int4 payload %.0f B" % report["int4_payload_B"])
for k in [int(x) for x in a.sizes.split(",")]:
    if k > len(mids):
        continue
    g, ns = gsum(mids, k)
    report["mid_%d" % k] = analyse(g, "MID  %d shards, %d scored" % (k, ns))
    report["mid_%d" % k]["n_scored"] = ns
if a.kfac:
    ks = load(a.kfac)
    A = {n: sum(s_["kfacA"][n] for s_ in ks).double().numpy() for n in ks[0]["kfacA"]}
    G = {n: sum(s_["kfacG"][n] for s_ in ks).double().numpy() for n in ks[0]["kfacG"]}
    k = max(int(x) for x in a.sizes.split(",") if int(x) <= len(mids))
    g, ns = gsum(mids, k)
    for side in ("A", "AG"):
        for al in [float(x) for x in a.alphas.split(",")]:
            key = "kfac_%s_%g_mid_%d" % (side, al, k)
            report[key] = analyse(precond(g, A, G, al, side), "KFAC %s alpha %g, MID %d shards" % (side, al, k))
if trues:
    for k in [int(x) for x in a.sizes.split(",")]:
        if k > len(trues):
            continue
        g, ns = gsum(trues, k)
        report["true_%d" % k] = analyse(g, "TRUE %d shards, %d scored (diagnostic: g at the decoded weights)" % (k, ns))
        report["true_%d" % k]["n_scored"] = ns
    # noise: sign agreement of g_true between two disjoint halves
    h = len(trues) // 2
    if h >= 1:
        g1, _ = gsum(trues[:h], h)
        g2, _ = gsum(trues[h:], len(trues) - h)
        num = sum((g1[n] * g2[n]).sum() for n in names)
        den = math.sqrt(sum((g1[n] ** 2).sum() for n in names) * sum((g2[n] ** 2).sum() for n in names))
        sa = np.mean(np.concatenate([(np.sign(g1[n]) == np.sign(g2[n])).reshape(-1) for n in names]))
        report["true_halves"] = {"cos": num / den, "sign_agree": float(sa)}
        print("g_true halves: cosine %.4f, sign agreement %.4f" % (num / den, sa))
if a.out:
    json.dump(report, open(a.out, "w"), indent=1)
