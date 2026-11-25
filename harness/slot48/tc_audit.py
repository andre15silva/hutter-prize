#!/usr/bin/env python3
"""tc_audit.py <out.json>: slot 48 step 1, transform-coding gain audit of the int4 matrices (CPU minutes).

For every quantised 2-D tensor (155) of p2l2x20 (integer codes q = deployed codes, i.e. rows already divided by their
step) and of the bf16 parent2 (rows divided by their RMS), and for both sides of the matrix:
  col side: the transform mixes the input dimension inside a row (rows are the samples, C = X^T X / n_rows)
  row side: the transform mixes output channels (columns are the samples, C = X X^T / n_cols)
gains per weight, in bits (0.5*log2 of a ratio):
  amgm   AM(eig C) / GM(eig C)                          the lit-review definition (fixed-rate view, generous)
  ec     GM(diag C) / GM(eig C)                         entropy-coded uniform step shared by the row (the real gain
                                                        of a KLT over what the container does today)
  null   the same two on a copy of X with all entries shuffled (i.i.d.): sample-covariance spread alone
  cv     ec with the KLT fitted on half the samples and evaluated on the other half (2-fold): no overfitting
  dct    GM(diag C) / GM(diag(D C D^T)) with a fixed orthonormal DCT-II: a transform that costs no basis
  fisher (col side, p2l2x20 only, layers with K-FAC A from slot 31) GM(c_jj a_jj) / GM(eig(C A)) - the metric-weighted
         gain of the optimal transform over scalar coding with per-column steps; and diagstep = what per-column steps
         alone would give under the metric over today's single step per row: AM(c_jj a_jj)/GM(c_jj a_jj) (fixed rate
         form, an upper bound)
net = gain - 0.10 (Gaussianisation penalty) - basis cost, basis = 8 bits x d(d-1)/2 / (#weights of the tensor).
"""
import json
import math
import re
import sys

import numpy as np
import torch

RUNS = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs"
P2 = RUNS + "/04-qgap/full/arms/p2l2x20/train/model.tch"
PAR = RUNS + "/04-qgap/full/parent2/train/model.tch"
KFAC = [RUNS + "/s31/r1/mid_%d.pt" % i for i in range(4)]
OUT = sys.argv[1]
rng = np.random.default_rng(48)
EPS_REL = 1e-6


def gm(x):
    x = np.maximum(x, EPS_REL * max(float(np.mean(x)), 1e-30))
    return float(np.exp(np.mean(np.log(x))))


def gains(X):
    """X: samples x dims. returns dict of gains in bits/weight (0.5 log2 ratio)."""
    n, d = X.shape
    C = X.T @ X / n
    ev = np.linalg.eigvalsh(C)
    dg = np.diag(C).copy()
    r = {"amgm": 0.5 * math.log2(max(float(ev.mean()), 1e-30) / gm(ev)),
         "ec": 0.5 * math.log2(gm(dg) / gm(ev))}
    # 2-fold cross-validated entropy-coded gain
    perm = rng.permutation(n)
    h = n // 2
    cvs = []
    for a, b in ((perm[:h], perm[h:]), (perm[h:], perm[:h])):
        Ca = X[a].T @ X[a] / len(a)
        _, V = np.linalg.eigh(Ca)
        Cb = X[b].T @ X[b] / len(b)
        vb = np.einsum("ij,jk,ki->i", V.T, Cb, V)
        cvs.append(0.5 * math.log2(gm(np.diag(Cb)) / gm(vb)))
    r["cv"] = float(np.mean(cvs))
    # fixed DCT-II
    k = np.arange(d)
    D = np.cos(np.pi * (k[None, :] + 0.5) * k[:, None] / d) * math.sqrt(2.0 / d)
    D[0] /= math.sqrt(2.0)
    vd = np.einsum("ij,jk,ik->i", D, C, D)
    r["dct"] = 0.5 * math.log2(gm(dg) / gm(vd))
    # null: entries shuffled
    Xs = rng.permutation(X.ravel()).reshape(n, d)
    Cs = Xs.T @ Xs / n
    evs = np.linalg.eigvalsh(Cs)
    r["null_amgm"] = 0.5 * math.log2(max(float(evs.mean()), 1e-30) / gm(evs))
    r["null_ec"] = 0.5 * math.log2(gm(np.diag(Cs)) / gm(evs))
    r["n"], r["d"] = n, d
    return r


R_REF = 3.0


def wf_theta_for_rate(v, R):
    lo, hi = 1e-300, float(v.max())
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        r = float(np.mean(np.maximum(0.0, 0.5 * np.log2(v / mid))))
        lo, hi = (mid, hi) if r > R else (lo, mid)
    return math.sqrt(lo * hi)


def wf_theta_for_dist(v, D):
    lo, hi = 1e-300, float(v.max())
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        d = float(np.minimum(v, mid).sum())
        lo, hi = (lo, mid) if d > D else (mid, hi)
    return math.sqrt(lo * hi)


def fisher_gain(X, A):
    """col side under metric A (d x d, input covariance). X: rows x d in code units."""
    n, d = X.shape
    C = X.T @ X / n
    A = A / np.trace(A) * d
    ea = np.linalg.eigvalsh(A)
    A = A + np.eye(d) * EPS_REL * ea.max()
    A = (A + A.T) / 2
    w, U = np.linalg.eigh(A)
    Ah = (U * np.sqrt(w)) @ U.T
    M = Ah @ C @ Ah
    ev = np.linalg.eigvalsh(M)
    ca = np.diag(C) * np.diag(A)
    # finite-rate version (Gaussian reverse water-filling): scalar reference with per-column allocation at 3.0 b/w,
    # rate of the optimal transform at the same metric-weighted distortion
    th = wf_theta_for_rate(ca, R_REF)
    D = np.minimum(ca, th).sum()
    th2 = wf_theta_for_dist(ev, D)
    r_klt = float(np.mean(np.maximum(0.0, 0.5 * np.log2(np.maximum(ev, 1e-300) / th2))))
    ad = np.diag(A)
    return {"fisher_wf": R_REF - r_klt,
            "colstep_hirate": 0.5 * math.log2(float(ad.mean()) / gm(ad)),
            "fisher_ec": 0.5 * math.log2(gm(ca) / gm(ev)),
            "fisher_metric_only": 0.5 * math.log2(gm(np.diag(A)) / gm(np.linalg.eigvalsh(A))),
            "diagstep_amgm": 0.5 * math.log2(float(ca.mean()) / gm(ca))}


def main():
    p2 = torch.load(P2, map_location="cpu", weights_only=True)
    par = torch.load(PAR, map_location="cpu", weights_only=True)
    A = {}
    for f in KFAC:
        m = torch.load(f, map_location="cpu", weights_only=False)
        for n, v in m["kfacA"].items():
            A[n] = A.get(n, 0) + v.double().numpy()
        del m
    names = [k[: -len(".quantize_weight.scale")] for k in p2 if k.endswith(".quantize_weight.scale")]
    rows = []
    for nm in names:
        w = p2[nm + ".weight"].double().numpy()
        s = p2[nm + ".quantize_weight.scale"].double().numpy().reshape(-1)
        qr = p2[nm + ".quantize_weight.qrow"].double().numpy().reshape(-1)
        s16 = torch.tensor(s).to(torch.bfloat16).double().numpy()
        safe = np.where(s16 == 0, 1.0, s16)
        q = np.clip(np.round(w / safe[:, None]), -qr[:, None], qr[:, None])
        live = np.abs(q).max(1) > 0
        q = q[live]
        wp = par[nm + ".weight"].double().numpy()
        rms = np.sqrt((wp ** 2).mean(1, keepdims=True))
        xp = (wp / np.where(rms == 0, 1, rms))[live]
        nw = q.size
        rec = {"name": nm, "shape": list(w.shape), "n_weights": int(w.size)}
        for tag, X in (("p2", q), ("par", xp)):
            for side, M in (("col", X), ("row", X.T)):
                n, d = M.shape
                if n < d:          # rank-deficient sample covariance: report nothing
                    continue
                g = gains(M)
                g["basis_bpw"] = 8.0 * d * (d - 1) / 2 / nw
                rec["%s_%s" % (tag, side)] = g
        key = nm + ".weight"
        if key in A and A[key].shape[0] == q.shape[1]:
            rec["p2_fisher"] = fisher_gain(q, A[key])
            rec["par_fisher"] = fisher_gain(xp, A[key])
        rows.append(rec)
        print(nm, json.dumps({k: (round(v["ec"], 3), round(v["null_ec"], 3), round(v["cv"], 3), round(v["dct"], 3))
                               for k, v in rec.items() if isinstance(v, dict) and "ec" in v}),
              json.dumps({k: {a: round(b, 3) for a, b in v.items()} for k, v in rec.items() if k.endswith("fisher")}),
              flush=True)

    # aggregates (weighted by #weights over the tensors where the side exists)
    agg = {}
    for key in ("p2_col", "p2_row", "par_col", "par_row"):
        sel = [r for r in rows if key in r]
        W = sum(r["n_weights"] for r in sel)
        a = {"tensors": len(sel), "weights": W, "share_of_all": W / sum(r["n_weights"] for r in rows)}
        for f in ("amgm", "ec", "cv", "dct", "null_amgm", "null_ec", "basis_bpw"):
            a[f] = sum(r[key][f] * r["n_weights"] for r in sel) / W
        a["net_lit_amgm"] = a["amgm"] - 0.10 - a["basis_bpw"]
        a["net_ec"] = a["ec"] - 0.10 - a["basis_bpw"]
        a["net_cv"] = a["cv"] - 0.10 - a["basis_bpw"]
        a["net_dct"] = a["dct"] - 0.10
        a["excess_amgm_over_null"] = a["amgm"] - a["null_amgm"]
        a["excess_ec_over_null"] = a["ec"] - a["null_ec"]
        best = sorted(sel, key=lambda r: -(r[key]["amgm"] - 0.10 - r[key]["basis_bpw"]))[:8]
        a["best_tensors_net_lit"] = [(r["name"], round(r[key]["amgm"] - 0.10 - r[key]["basis_bpw"], 3),
                                      round(r[key]["cv"] - 0.10 - r[key]["basis_bpw"], 3)) for r in best]
        agg[key] = a
    for key in ("p2_fisher", "par_fisher"):
        sel = [r for r in rows if key in r]
        W = sum(r["n_weights"] for r in sel)
        agg[key] = {"tensors": len(sel), "weights": W}
        for f in ("fisher_wf", "colstep_hirate", "fisher_ec", "fisher_metric_only", "diagstep_amgm"):
            agg[key][f] = sum(r[key][f] * r["n_weights"] for r in sel) / W
    json.dump({"tensors": rows, "aggregate": agg}, open(OUT, "w"), indent=1)
    print(json.dumps(agg, indent=1))


if __name__ == "__main__":
    main()
