#!/usr/bin/env python3
"""uvar35.py: where do the int4 codes sit relative to their conditional optimum?  Unbiased estimate of E[u^2] per
family from independent shards, u = Newton offset of the full-stream loss in grid steps (diagonal model).

Shard a gives z_a = -g_a * s * (N_TOT / n_a) / (2 * kappa_nats), an unbiased but very noisy estimate of u
(g_a = d nats / d w_eff summed over shard a, at the decoded weights; kappa_nats = K-FAC curvature of one step on the
whole stream).  For independent shards E[z_a z_b] = u^2 (a != b), so the mean of z_a z_b over pairs and over the
weights of a family estimates E[u^2] there.  Uniform u in a cell of width 1 gives 1/12 = 0.083; u = 0 (codes at
their optimum) gives 0.  Standard errors from the spread of the per-pair means."""
import itertools
import math
import sys

import numpy as np
import torch

R1 = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/r1"
N_TOT = 487_298_491
A, G, true = {}, {}, []
for i in range(4):
    m = torch.load(f"{R1}/mid_{i}.pt", map_location="cpu", weights_only=False)
    for n, v in m["kfacA"].items():
        A[n] = A.get(n, 0) + v.double()
    for n, v in m["kfacG"].items():
        G[n] = G.get(n, 0) + v.double()
    if i == 0:
        qd, sd = m["q"], m["s"]
    nk = (m["n_scored"] if i == 0 else nk + m["n_scored"])
    del m
    t = torch.load(f"{R1}/true_{i}.pt", map_location="cpu", weights_only=False)
    true.append((t["n_scored"], {n: v.double().numpy() for n, v in t["grad"].items()}))
    del t
N_ROWS = float(np.median([float(torch.trace(A[f"blocks.{b}.mlp.up.weight"])) / 192.0 for b in range(16)]))
names = sorted(set(A) & set(G))
fams = {}
for n in names:
    s = sd[n].numpy().astype(np.float64).reshape(-1)
    F = np.outer(torch.diagonal(G[n]).numpy(), torch.diagonal(A[n]).numpy()) / N_ROWS   # nats/unit^2 on nk tokens
    kap_nats = 0.5 * F * s[:, None] ** 2 * (N_TOT / nk)                                  # full stream, one step
    live = (s != 0)[:, None] & (kap_nats > 0)
    z = []
    for na, g in true:
        z.append(np.where(live, -g[n] * s[:, None] * (N_TOT / na) / (2.0 * np.where(live, kap_nats, 1.0)), 0.0))
    fam = ".".join(n.split(".")[2:-1]) if n.startswith("blocks") else n.rsplit(".", 1)[0]
    kb = np.where(live, np.floor(np.log2(np.maximum(kap_nats / math.log(2), 1e-9))), -99)
    fams.setdefault(fam, []).append((z, live, kb))
print("%-40s %9s %9s %9s %9s" % ("family", "weights", "E[u^2]", "stderr", "E[z^2]"))
allp = []
for fam, parts in sorted(fams.items()):
    pairs = []
    for a, b in itertools.combinations(range(4), 2):
        num = sum(float((z[a] * z[b])[lv].sum()) for z, lv, _ in parts)
        den = sum(int(lv.sum()) for _, lv, _ in parts)
        pairs.append(num / den)
    z2 = sum(float((z[0] ** 2)[lv].sum()) for z, lv, _ in parts) / den
    p = np.array(pairs)
    allp.append((den, p))
    print("%-40s %9d %9.4f %9.4f %9.3g" % (fam, den, p.mean(), p.std(ddof=1) / math.sqrt(len(p)), z2))
den = sum(d for d, _ in allp)
p = sum(d * pp for d, pp in allp) / den
print("%-40s %9d %9.4f %9.4f" % ("ALL (weighted)", den, p.mean(), p.std(ddof=1) / math.sqrt(len(p))))
# by kappa (bits) octave, all families
print("\nby kappa octave (bits): octave, weights, E[u^2], stderr")
octs = {}
for parts in fams.values():
    for z, lv, kb in parts:
        for o in np.unique(kb[lv]):
            sel = lv & (kb == o)
            d = octs.setdefault(int(o), [0, np.zeros(6)])
            d[0] += int(sel.sum())
            d[1] += np.array([float((z[a] * z[b])[sel].sum()) for a, b in itertools.combinations(range(4), 2)])
for o in sorted(octs):
    n, sm = octs[o]
    pp = sm / n
    print("  2^%-3d %9d %9.4f %9.4f" % (o, n, pp.mean(), pp.std(ddof=1) / math.sqrt(6)))
