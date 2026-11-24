#!/usr/bin/env python3
"""soft35.py: ceiling of soft (stochastic / bits-back / relative-entropy) coding of the int4 weights, from slot 31's
K-FAC factors (p2l2x20 container, 4 shards x ~250 k scored tokens, weights at the pair midpoints).

Per weight w (row o, column i) of every int4 linear layer:
  F_oi  = G_oo * A_ii / N_rows                 (K-FAC diagonal of the empirical Fisher, summed over the shard rows)
  kappa = 0.5 * F_oi * s_o^2 * N_TOT / n_scored / ln 2    (bits of data over the whole stream for a one-step move)
Quadratic model around an unknown continuous optimum mu: L_k = kappa (k - mu)^2 bits; rate R_k = -log2 p(k) from the
container's symbol table.  S counts the rate twice: deterministic cost min_k (2 R_k + L_k); soft (optimal q over the
grid, coded by relative-entropy coding, both copies carry the same index) -2 log2 sum_k 2^-(R_k + L_k / 2).
Gain(mu) = deterministic - soft >= 0, averaged over mu uniform in the cell that the deterministic rule maps to the
shipped code q.  Also: calibration of the K-FAC curvature against the measured midpoint loss of slot 31.
"""
import glob
import json
import math
import sys

import numpy as np
import torch

R1 = sys.argv[1] if len(sys.argv) > 1 else "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/r1"
OUT = sys.argv[2] if len(sys.argv) > 2 else "soft35.json"
N_TOT = 487_298_491
LN2 = math.log(2.0)

# global symbol code lengths of the p2l2x20 container (baseline.txt of slot 31, adaptive coder, bits/symbol)
RATE = {-7: 4.605, -6: 5.867, -5: 5.081, -4: 4.044, -3: 5.992, -2: 2.279, -1: 7.373, 0: 1.880,
        1: 7.314, 2: 2.276, 3: 6.144, 4: 4.010, 5: 5.060, 6: 5.864, 7: 4.590}
K = np.arange(-7, 8)
Rk = np.array([RATE[int(k)] for k in K])

A, G = {}, {}
n_scored = 0
loss_true = loss_mid = 0.0
qd = sd = None
for i in range(4):
    m = torch.load(f"{R1}/mid_{i}.pt", map_location="cpu", weights_only=False)
    t = torch.load(f"{R1}/true_{i}.pt", map_location="cpu", weights_only=False)
    assert m["docs"] == t["docs"] and m["n_scored"] == t["n_scored"]
    n_scored += m["n_scored"]
    loss_true += t["loss_nats"]
    loss_mid += m["loss_nats"]
    for n, v in m["kfacA"].items():
        A[n] = A.get(n, 0) + v.double()
    for n, v in m["kfacG"].items():
        G[n] = G.get(n, 0) + v.double()
    if qd is None:
        qd, sd = m["q"], m["s"]
    del m, t
names = sorted(set(A) & set(G))
print("layers with K-FAC factors:", len(names), " scored tokens:", n_scored)
nrows = [float(torch.trace(A[f"blocks.{b}.mlp.up.weight"])) / 192.0 for b in range(16)]
print("rows from trace(A_up)/192 per block: min %.0f max %.0f" % (min(nrows), max(nrows)))
N_ROWS = float(np.median(nrows))
scale = N_TOT / n_scored / LN2

kap_all, q_all, fam_all = [], [], []
pred_mid = 0.0
for n in names:
    q = qd[n].numpy().astype(np.int64)
    s = sd[n].numpy().astype(np.float64).reshape(-1)
    a = torch.diagonal(A[n]).numpy()
    g = torch.diagonal(G[n]).numpy()
    F = np.outer(g, a) / N_ROWS                       # nats per unit^2, summed over the shard rows
    k1 = 0.5 * F * (s[:, None] ** 2)                  # nats on the shard for a one-step move
    disp = np.abs(q) >= 2
    pred_mid += float((k1[disp] / 4.0).sum())         # half-step move of every |q| >= 2 weight
    live = s != 0
    kap_all.append((k1[live] * scale).ravel())
    q_all.append(q[live].ravel())
    fam = n.split(".")[-2] if n.startswith("blocks") else n.split(".")[0]
    fam = ".".join(n.split(".")[2:-1]) if n.startswith("blocks") else n.rsplit(".", 1)[0]
    fam_all.append(np.full(q[live].size, fam, dtype=object))
kap = np.concatenate(kap_all)
qq = np.concatenate(q_all)
fam = np.concatenate(fam_all)
meas_mid = loss_mid - loss_true
print("calibration on the shards: measured midpoint loss %.0f nats, K-FAC diagonal predicts %.0f nats (ratio %.2f)"
      % (meas_mid, pred_mid, pred_mid / meas_mid))

# soft gain table over (kappa bin, q): mu on a fine grid, cell = argmin_k (2 R_k + kappa (k-mu)^2)
mu = np.linspace(-7.5, 7.5, 6001)
edges = np.logspace(-4, 5, 181)
centres = np.sqrt(edges[:-1] * edges[1:])


def table(two_copies=True, rate=True, width=1.0):
    """width: mu is uniform on the part of the deterministic cell of q within +-width/2 steps of q (1 = whole cell)"""
    T = np.zeros((len(centres), 15))
    for j, kc in enumerate(centres):
        L = kc * (K[None, :] - mu[:, None]) ** 2
        R = Rk[None, :] if rate else np.zeros((1, 15))
        if two_copies:
            det = (2 * R + L).min(1)
            arg = (2 * R + L).argmin(1)
            x = -(R + L / 2.0)
            m = x.max(1, keepdims=True)
            soft = -2.0 * (m[:, 0] + np.log2(np.exp2(x - m).sum(1)))
        else:
            det = (R + L).min(1)
            arg = (R + L).argmin(1)
            x = -(R + L)
            m = x.max(1, keepdims=True)
            soft = -(m[:, 0] + np.log2(np.exp2(x - m).sum(1)))
        gain = det - soft
        for c in range(15):
            sel = (arg == c) & (np.abs(mu - K[c]) <= width / 2.0 + 1e-9)
            T[j, c] = gain[sel].mean() if sel.any() else 0.0
    return T


res = {"n_scored": n_scored, "n_rows_shard": N_ROWS, "calibration_pred_over_meas": pred_mid / meas_mid,
       "weights": int(kap.size)}
kb = np.clip(np.searchsorted(edges, kap) - 1, 0, len(centres) - 1)
qi = qq + 7
for tag, tc, rt, wd in [("S_two_copies_rate", True, True, 1.0), ("one_copy_rate", False, True, 1.0),
                       ("one_copy_flat", False, False, 1.0), ("S_two_copies_rate_mu_within_quarter", True, True, 0.5),
                       ("S_two_copies_rate_mu_within_tenth", True, True, 0.2), ("S_two_copies_rate_mu_at_code", True, True, 0.0)]:
    T = table(tc, rt, wd)
    g = T[kb, qi]
    res[tag + "_bits"] = float(g.sum())
    res[tag + "_KB"] = float(g.sum() / 8 / 1000)
    print("%-20s gain %.1f KB (%.4f bits/weight)" % (tag, g.sum() / 8 / 1000, g.mean()))
    if tag == "S_two_copies_rate":
        byfam = {}
        for f in np.unique(fam):
            sel = fam == f
            byfam[f] = [int(sel.sum()), float(np.median(kap[sel])), float(g[sel].sum() / 8 / 1000)]
        res["by_family"] = byfam
# the curvature itself
qs = np.quantile(kap, [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99])
res["kappa_quantiles_bits"] = [float(x) for x in qs]
for thr in (0.5, 1, 2, 4, 8.66, 16, 32):
    res["share_kappa_below_%g" % thr] = float((kap < thr).mean())
print("kappa quantiles (bits, 1/5/10/25/50/75/90/99 %):", " ".join("%.3g" % x for x in qs))
print("share below 1 / 4 / 8.66 bits: %.3f / %.3f / %.3f" % ((kap < 1).mean(), (kap < 4).mean(), (kap < 8.66).mean()))
for f, v in sorted(res["by_family"].items(), key=lambda x: -x[1][2])[:12]:
    print("  %-40s n=%8d median kappa %.3g  gain %.1f KB" % (f, v[0], v[1], v[2]))
json.dump(res, open(OUT, "w"), indent=1)
np.savez_compressed(OUT.replace(".json", "_kappa.npz"), kappa=kap.astype(np.float32), q=qq.astype(np.int8))
