#!/usr/bin/env python3
"""coup35.py: is the gradient energy at the int4 codes explained by independent rounding errors in the coupled
(K-FAC) quadratic?  And how much of the rounding loss could input-coupled (GPTQ/OBQ-style) rounding remove?

Measured (cross-shard, unbiased): E[u^2], u = diagonal Newton offset in grid steps, weights with kappa >= 1 bit.
Predicted for e_oj iid uniform(+-s_o/2): g_oi = sum_{o',j} G_oo' A_ij e_o'j (full-stream scaling cancels in u), so
  E[u^2 | o,i] = sum_o' G_oo'^2 s_o'^2 * sum_j A_ij^2 / (12 G_oo^2 A_ii^2 s_o^2).
Rounding loss of iid errors (diagonal of H only): sum kappa/12 bits.  Input-coupled sequential rounding (OBQ/GPTQ,
high-rate approximation): per row s^2/12 * G_oo * sum_i D_i with D the LDL^T pivots of A instead of sum_i A_ii.
"""
import itertools
import math

import numpy as np
import torch

R1 = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/r1"
N_TOT = 487_298_491
A, G, true = {}, {}, []
nk = 0
for i in range(4):
    m = torch.load(f"{R1}/mid_{i}.pt", map_location="cpu", weights_only=False)
    for n, v in m["kfacA"].items():
        A[n] = A.get(n, 0) + v.double()
    for n, v in m["kfacG"].items():
        G[n] = G.get(n, 0) + v.double()
    if i == 0:
        qd, sd = m["q"], m["s"]
    nk += m["n_scored"]
    del m
    t = torch.load(f"{R1}/true_{i}.pt", map_location="cpu", weights_only=False)
    true.append((t["n_scored"], {n: v.double().numpy() for n, v in t["grad"].items()}))
    del t
N_ROWS = float(np.median([float(torch.trace(A[f"blocks.{b}.mlp.up.weight"])) / 192.0 for b in range(16)]))
fam_stats = {}
for n in sorted(set(A) & set(G)):
    s = sd[n].numpy().astype(np.float64).reshape(-1)
    Am = A[n].numpy()
    Gm = G[n].numpy()
    a = np.diag(Am).copy()
    g = np.diag(Gm).copy()
    F = np.outer(g, a) / N_ROWS
    kap_nats = 0.5 * F * s[:, None] ** 2 * (N_TOT / nk)
    kap_bits = kap_nats / math.log(2)
    live = (s != 0)[:, None] & (kap_bits >= 1.0)
    # measured
    z = [np.where(live, -gr[n] * s[:, None] * (N_TOT / na) / (2.0 * np.where(live, kap_nats, 1.0)), 0.0) for na, gr in true]
    cross = [float((z[x] * z[y])[live].sum()) for x, y in itertools.combinations(range(4), 2)]
    # predicted (separable)
    ok_o = (s != 0) & (g > 0)
    ok_i = a > 0
    ao = np.zeros_like(s)
    ao[ok_o] = (Gm[np.ix_(ok_o, ok_o)] ** 2 @ (s[ok_o] ** 2)) / (g[ok_o] ** 2 * s[ok_o] ** 2)
    bi = np.zeros_like(a)
    bi[ok_i] = (Am[np.ix_(ok_i, ok_i)] ** 2).sum(1) / a[ok_i] ** 2
    pred = (ao[:, None] * bi[None, :] / 12.0)[live].sum()
    # rounding loss (iid) and OBQ potential: pivots of A (damped)
    Ad = Am[np.ix_(ok_i, ok_i)] + np.eye(int(ok_i.sum())) * 1e-8 * a[ok_i].mean()
    L = np.linalg.cholesky(Ad)
    piv = np.diag(L) ** 2
    ratio = piv.sum() / a[ok_i].sum()
    rl = float(kap_bits[(s != 0)[:, None] & np.ones_like(kap_bits, bool)].sum() / 12.0)
    fam = ".".join(n.split(".")[2:-1]) if n.startswith("blocks") else n.rsplit(".", 1)[0]
    d = fam_stats.setdefault(fam, dict(n=0, cross=np.zeros(6), pred=0.0, rl=0.0, rl_obq=0.0))
    d["n"] += int(live.sum())
    d["cross"] += np.array(cross)
    d["pred"] += float(pred)
    d["rl"] += rl
    d["rl_obq"] += rl * ratio
print("rows per shard set %.0f, scored %d" % (N_ROWS, nk))
print("%-38s %8s %9s %7s %9s %10s %10s" % ("family", "weights", "meas E[u2]", "stderr", "pred E[u2]", "round KB", "OBQ KB"))
T = dict(rl=0.0, rl_obq=0.0)
for fam, d in sorted(fam_stats.items()):
    c = d["cross"] / d["n"]
    print("%-38s %8d %9.3f %7.3f %9.3f %10.1f %10.1f" % (fam, d["n"], c.mean(), c.std(ddof=1) / math.sqrt(6),
          d["pred"] / d["n"], d["rl"] / 8000, d["rl_obq"] / 8000))
    T["rl"] += d["rl"]
    T["rl_obq"] += d["rl_obq"]
print("rounding loss of iid errors (diag H, full stream): %.0f KB of transformer bits; after ideal input-coupled "
      "rounding: %.0f KB" % (T["rl"] / 8000, T["rl_obq"] / 8000))
