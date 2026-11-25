#!/usr/bin/env python3
"""dq48.py: slot 48 step 2. Dependent (trellis) quantisation vs scalar entropy-constrained quantisation (ECSQ) of the
bf16 parent2 weights, PTQ, at matched coded bytes.

Both schemes produce, per int4 matrix, integer levels L in [-7, 7] on a per-row bf16 step D_r (so the deployed int4
kernels and the container's value range are unchanged), chosen by rate-distortion optimisation of
    sum_i f_i (w_i - L_i D_r)^2 + lam * bits_i
with f_i = the K-FAC diagonal (G_oo A_ii) of slot 31 (p2l2x20, 1.01 M tokens), in bits of data over the full stream per
unit^2 (as slot 35's kappa).  bits_i = -log2 p(symbol | context), tables re-estimated per tensor (3 passes).
  ecsq  : symbol = L (15 values), context = tensor                                (NP2-like order-0 per tensor)
  dq4/dq8: two quantisers Q0 = {0, +-2, +-4, +-6} (index k -> 2k), Q1 = {0, +-1, +-3, +-5, +-7} (k -> 2k - sgn k);
          a 4-/8-state machine driven by the parity of k picks the quantiser of the next weight (along the row,
          state 0 at every row start); symbol = k, context = (tensor, state).  Viterbi per row.
Rate model: adaptive Krichevsky-Trofimov code length per (tensor, context) (sequential, model cost included); slot 03
measured order-0 adaptive per tensor within +0.2 % of the real NP2 coder on the shipped codes.  Embedding tables (no
K-FAC factor) are quantised identically in every arm (RTN on the per-row MSE step) and counted in the bytes.

modes:
  sweep <out.jsonl> <scheme> <alpha,..> <lam,..>    rate / predicted loss for a grid (multiprocessing over tensors)
  make  <out.npz> <scheme> <alpha> <lam>            weights (float L*D, deployable) + per-tensor stats json
  design                                            pick the 8-state machine on a Laplacian source (prints)
"""
import json
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
from math import lgamma as _lg


def gammaln(x):
    if np.ndim(x) == 0:
        return _lg(float(x))
    return np.array([_lg(float(v)) for v in np.ravel(x)]).reshape(np.shape(x))

RUNS = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs"
P2 = RUNS + "/04-qgap/full/arms/p2l2x20/train/model.tch"
PAR = RUNS + "/04-qgap/full/parent2/train/model.tch"
KFAC = [RUNS + "/s31/r1/mid_%d.pt" % i for i in range(4)]
N_TOT = 487_298_491
NPASS = 3

# ---- state machines --------------------------------------------------------------------------------------------
# VVC / NNC 4-state: next = TR[s][parity], quantiser = s >> 1
TR4 = np.array([[0, 2], [2, 0], [1, 3], [3, 1]])
QID4 = np.array([0, 0, 1, 1])
# 8-state: chosen by `design` (recursive linear family, see machine8)
DESIGN8 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dq8_design.json")


def machine(scheme):
    if scheme == "dq4":
        return TR4, QID4
    if scheme == "dq8":
        d = json.load(open(DESIGN8))
        return np.array(d["TR"]), np.array(d["qid"])
    raise ValueError(scheme)


Q0K = np.arange(-3, 4)            # indices of Q0, level 2k
Q1K = np.arange(-4, 5)            # indices of Q1, level 2k - sgn k
Q0L = 2 * Q0K
Q1L = 2 * Q1K - np.sign(Q1K)


def kt_bits(counts):
    """adaptive KT code length (bits) of a sequence with these symbol counts (order irrelevant)"""
    counts = np.asarray(counts, np.float64)
    K = counts.size
    n = counts.sum()
    return float((gammaln(n + K / 2) - gammaln(K / 2) - (gammaln(counts + 0.5) - gammaln(0.5)).sum()) / math.log(2))


def table_bits(counts):
    """-log2 p for the rate table used inside the RDO (counts + 0.5)"""
    c = np.asarray(counts, np.float64) + 0.5
    return -np.log2(c / c.sum())


# ---- quantisers on one tensor ------------------------------------------------------------------------------------
def ecsq(W, D, F, lam, qmax, init_bits=None):
    """W, F: rows x cols; D: rows. returns levels (int8), counts"""
    levels = np.arange(-7, 8)
    X = W / D[:, None]
    bits = init_bits if init_bits is not None else np.abs(levels) * 0.6 + 1.5
    for _ in range(NPASS):
        # cost[r, c, j] = F * D^2 * (x - level)^2 + lam * bits[j]
        best = None
        L = np.zeros(W.shape, np.int8)
        for j, lv in enumerate(levels):
            ok = np.abs(lv) <= qmax[:, None]
            c = F * (D[:, None] ** 2) * (X - lv) ** 2 + lam * bits[j]
            c = np.where(ok, c, np.inf)
            if best is None:
                best = c
                L[:] = lv
            else:
                m = c < best
                best = np.where(m, c, best)
                L[m] = lv
        counts = np.bincount(L.ravel().astype(np.int64) + 7, minlength=15)
        bits = table_bits(counts)
    return L, {"all": counts}


def dq(W, D, F, lam, TR, QID, init_bits=None):
    """Viterbi over each row. returns levels (int8) and counts per state context"""
    R, C = W.shape
    S = len(QID)
    X = W / D[:, None]
    FD = F * (D[:, None] ** 2)
    # rate tables per state: over Q0K (7) or Q1K (9)
    if init_bits is None:
        bits = [np.abs(Q0K) * 1.2 + 1.5 if QID[s] == 0 else np.abs(Q1K) * 1.2 + 1.0 for s in range(S)]
    else:
        bits = init_bits
    for _ in range(NPASS):
        J = np.full((R, S), np.inf)
        J[:, 0] = 0.0
        bp_s = np.zeros((C, R, S), np.int8)   # previous state
        bp_k = np.zeros((C, R, S), np.int8)   # index k
        for c in range(C):
            x = X[:, c][:, None]
            fd = FD[:, c][:, None]
            NJ = np.full((R, S), np.inf)
            for s in range(S):
                if not np.isfinite(J[:, s]).any():
                    continue
                ks, lv = (Q0K, Q0L) if QID[s] == 0 else (Q1K, Q1L)
                cost = J[:, s][:, None] + fd * (x - lv[None, :]) ** 2 + lam * bits[s][None, :]   # R x nk
                for par in (0, 1):
                    sel = (np.abs(ks) & 1) == par
                    if not sel.any():
                        continue
                    cs = cost[:, sel]
                    j = cs.argmin(1)
                    v = cs[np.arange(R), j]
                    ns = TR[s][par]
                    m = v < NJ[:, ns]
                    NJ[:, ns] = np.where(m, v, NJ[:, ns])
                    bp_s[c, m, ns] = s
                    bp_k[c, m, ns] = ks[sel][j][m]
            J = NJ
        # traceback
        s = J.argmin(1)
        K = np.zeros((R, C), np.int8)
        ST = np.zeros((R, C), np.int8)
        ar = np.arange(R)
        for c in range(C - 1, -1, -1):
            K[:, c] = bp_k[c, ar, s]
            s = bp_s[c, ar, s].astype(np.int64)
        # states along the path (forward) for contexts
        st = np.zeros(R, np.int64)
        for c in range(C):
            ST[:, c] = st
            st = TR[st, np.abs(K[:, c]) & 1]
        counts = {}
        newbits = []
        for s2 in range(S):
            ks = Q0K if QID[s2] == 0 else Q1K
            m = ST == s2
            cnt = np.bincount((K[m].astype(np.int64) - ks[0]), minlength=ks.size)[: ks.size]
            counts[s2] = cnt
            newbits.append(table_bits(cnt))
        bits = newbits
    qsel = QID[ST]
    L = np.where(qsel == 0, 2 * K, 2 * K - np.sign(K)).astype(np.int8)
    return L, counts


# ---- data ----------------------------------------------------------------------------------------------------------
_G = {}


def mse_step(w, qmax, ngrid=76, cmin=0.25):
    amax = np.abs(w).max(1)
    best = np.full(w.shape[0], np.inf)
    s = amax / qmax
    for c in np.linspace(cmin, 1.0, ngrid):
        sc = bf16(c * amax / qmax)
        sc = np.where(sc == 0, 1.0, sc)
        deq = np.clip(np.round(w / sc[:, None]), -qmax[:, None], qmax[:, None]) * sc[:, None]
        err = ((w - deq) ** 2).sum(1)
        b = err < best
        best = np.where(b, err, best)
        s = np.where(b, c * amax / qmax, s)
    return np.where(amax == 0, 1.0, s)


def bf16(x):
    return torch.tensor(np.asarray(x, np.float32)).to(torch.bfloat16).double().numpy()


GCLIP = 2.0
FFLOOR = 1e-3


def load(gauge=False):
    """gauge: use the relu^2 MLP's per-hidden-unit scale symmetry (up row j * c_j, down column j / c_j^2: the same
    function in float) to equalise the K-FAC input weight a_jj of mlp.down's columns, c_j = (GM(a)/a_j)^(1/4) clipped
    to [1/GCLIP, GCLIP]; up's rows have their own step, so their codes are unaffected up to the bf16 step."""
    p2 = torch.load(P2, map_location="cpu", weights_only=True)
    par = torch.load(PAR, map_location="cpu", weights_only=True)
    A, G = {}, {}
    n_scored = 0
    for f in KFAC:
        m = torch.load(f, map_location="cpu", weights_only=False)
        n_scored += m["n_scored"]
        for n, v in m["kfacA"].items():
            A[n] = A.get(n, 0) + torch.diagonal(v.double()).numpy()
        for n, v in m["kfacG"].items():
            G[n] = G.get(n, 0) + torch.diagonal(v.double()).numpy()
        del m
    nrows = float(np.median([A["blocks.%d.mlp.up.weight" % b].sum() / 192.0 for b in range(16)]))
    scale = N_TOT / n_scored / math.log(2)
    names = [k[: -len(".quantize_weight.scale")] for k in p2 if k.endswith(".quantize_weight.scale")]
    cg = {}
    if gauge:
        for b in range(16):
            a = A["blocks.%d.mlp.down.weight" % b]
            g = float(np.exp(np.mean(np.log(np.maximum(a, 1e-12 * a.max())))))
            cg[b] = np.clip((g / np.maximum(a, 1e-12 * a.max())) ** 0.25, 1 / GCLIP, GCLIP)
    T = []
    for nm in names:
        w = par[nm + ".weight"].double().numpy()
        gsc = None
        if gauge and nm.startswith("blocks.") and nm.endswith(("mlp.up", "mlp.down")):
            b = int(nm.split(".")[1])
            if nm.endswith("mlp.up"):
                w = w * cg[b][:, None]
                gsc = ("row", 1.0 / cg[b] ** 2)
            else:
                w = w / cg[b][None, :] ** 2
                gsc = ("col", cg[b] ** 4)
        qmax = p2[nm + ".quantize_weight.qrow"].double().numpy().reshape(-1)
        D = bf16(mse_step(w, qmax))
        key = nm + ".weight"
        if key in A:
            F = 0.5 * np.outer(G[key], A[key]) / nrows * scale     # bits of data (full stream) per unit^2
            if gsc is not None:
                F = F * (gsc[1][:, None] if gsc[0] == "row" else gsc[1][None, :])
            # floor: K-FAC on 1 M tokens has exact zeros (output rows with zero gradient); without a floor every level
            # ties there and the RDO picks an arbitrary one (bug in the first sweep). Nearest level wins ties now.
            F = F + FFLOOR * F.mean()
        else:
            F = None
        T.append({"name": nm, "w": w, "qmax": qmax, "D": D, "F": F})
    return T


def run_tensor(args):
    i, scheme, alpha, lam = args
    t = _G["T"][i]
    w, qmax, F = t["w"], t["qmax"], t["F"]
    if scheme.endswith("m") and F is not None:     # plain MSE inside each row (row weight kept for lambda)
        F = np.repeat(F.mean(1, keepdims=True), F.shape[1], 1)
        scheme = scheme[:-1]
    D = bf16(t["D"] * alpha) if F is not None else t["D"]
    D = np.where(D == 0, 1.0, D)
    if F is None or scheme == "rtn":
        L = np.clip(np.round(w / D[:, None]), -qmax[:, None], qmax[:, None]).astype(np.int8)
        counts = {"all": np.bincount(L.ravel().astype(np.int64) + 7, minlength=15)}
    elif scheme == "ecsq" or (qmax != 7).any():
        L, counts = ecsq(w, D, F, lam, qmax)
    else:
        TR, QID = machine(scheme)
        L, counts = dq(w, D, F, lam, TR, QID)
    err = w - L * D[:, None]
    rate = sum(kt_bits(c) for c in counts.values())
    pred = float((F * err ** 2).sum()) if F is not None else 0.0
    hist = np.bincount(L.ravel().astype(np.int64) + 7, minlength=15)
    return {"i": i, "name": t["name"], "n": int(w.size), "kfac": F is not None, "rate_bits": rate,
            "pred_bits": pred, "hist": hist.tolist(), "L": L, "D": D}


def init_pool(T):
    _G["T"] = T


def sweep(out, scheme, alphas, lams, procs):
    T = load(scheme.endswith("g"))
    tag, scheme = scheme, scheme[:-1] if scheme.endswith("g") else scheme
    with Pool(procs, initializer=init_pool, initargs=(T,)) as pool:
        for a in alphas:
            for lam in lams:
                res = pool.map(run_tensor, [(i, scheme, a, lam) for i in range(len(T))])
                tot = {"scheme": tag, "alpha": a, "lam": lam,
                       "rate_bytes": sum(r["rate_bits"] for r in res) / 8,
                       "rate_bytes_kfac": sum(r["rate_bits"] for r in res if r["kfac"]) / 8,
                       "n_kfac": sum(r["n"] for r in res if r["kfac"]),
                       "pred_loss_bits": sum(r["pred_bits"] for r in res),
                       "hist": np.sum([r["hist"] for r in res], 0).tolist()}
                tot["bpw_kfac"] = 8 * tot["rate_bytes_kfac"] / tot["n_kfac"]
                h = np.array(tot["hist"], float)
                tot["odd_share"] = float(h[np.abs(np.arange(-7, 8)) % 2 == 1].sum() / h.sum())
                with open(out, "a") as fh:
                    fh.write(json.dumps(tot) + "\n")
                print(json.dumps({k: tot[k] for k in ("scheme", "alpha", "lam", "rate_bytes", "bpw_kfac",
                                                      "pred_loss_bits", "odd_share")}), flush=True)


def make(out, scheme, alpha, lam, procs):
    T = load(scheme.endswith("g"))
    tag, scheme = scheme, scheme[:-1] if scheme.endswith("g") else scheme
    with Pool(procs, initializer=init_pool, initargs=(T,)) as pool:
        res = pool.map(run_tensor, [(i, scheme, alpha, lam) for i in range(len(T))])
    arrs = {}
    for r in res:
        arrs[r["name"] + ".weight"] = (r["L"].astype(np.float64) * r["D"][:, None]).astype(np.float32)
        arrs[r["name"] + ".L"] = r["L"]
        arrs[r["name"] + ".D"] = r["D"].astype(np.float32)
    np.savez(out, **arrs)
    stats = {"scheme": tag, "alpha": alpha, "lam": lam, "rate_bytes": sum(r["rate_bits"] for r in res) / 8,
             "pred_loss_bits": sum(r["pred_bits"] for r in res),
             "hist": np.sum([r["hist"] for r in res], 0).tolist(),
             "tensors": [{k: r[k] for k in ("name", "n", "rate_bits", "pred_bits", "hist")} for r in res]}
    json.dump(stats, open(out.replace(".npz", ".json"), "w"))
    print(json.dumps({k: stats[k] for k in ("scheme", "alpha", "lam", "rate_bytes", "pred_loss_bits")}))


def lin(s, mask):
    return bin(s & mask).count("1") & 1


def machine8(hmask, qmask):
    """recursive 8-state machine generalising the VVC 4-state one: next = ((p ^ h(s)) << 2) | (s >> 1),
    h, qid = parities of bit subsets of the state"""
    TR = np.array([[((p ^ lin(s, hmask)) << 2) | (s >> 1) for p in (0, 1)] for s in range(8)])
    Q = np.array([lin(s, qmask) for s in range(8)])
    return TR, Q


def rd_point(W, F, scheme, step, lam, TR=None, Q=None):
    R = W.shape[0]
    D = np.full(R, step)
    if scheme == "ecsq":
        L, c = ecsq(W, D, F, lam, np.full(R, 7.0))
    else:
        L, c = dq(W, D, F, lam, TR, Q)
    return sum(kt_bits(x) for x in c.values()) / W.size, float(((W - L * step) ** 2).mean())


def design():
    """(1) pick the 8-state machine in the recursive linear family on a Laplacian source; (2) RD curves of ecsq, dq4,
    dq8 on that source (unit variance), rate gain at equal MSE near 3 b/w."""
    rng = np.random.default_rng(1)
    R, C = 256, 192
    W = rng.laplace(size=(R, C)) / math.sqrt(2)
    F = np.ones((R, C))
    # sanity: 4-state VVC table = the 2-bit member of the family (h = bit0, q = bit1)
    best = None
    for hmask in range(8):
        for qmask in range(1, 8):
            TR, Q = machine8(hmask, qmask)
            if len(set(TR.ravel())) < 8:
                continue
            r, d = rd_point(W, F, "dq", 0.4, 0.02, TR, Q)
            j = d + 0.02 * r
            if best is None or j < best[0]:
                best = (j, hmask, qmask, r, d)
            print("8-state h=%d q=%d rate %.4f mse %.6f J %.6f" % (hmask, qmask, r, d, j), flush=True)
    _, hm, qm, _, _ = best
    TR8b, Q8b = machine8(hm, qm)
    json.dump({"hmask": hm, "qmask": qm, "TR": TR8b.tolist(), "qid": Q8b.tolist()}, open(DESIGN8, "w"))
    print("best 8-state", best, TR8b.tolist(), Q8b.tolist())
    curves = {}
    for sch, steps in (("ecsq", (0.3, 0.36, 0.43, 0.5, 0.6, 0.72)), ("dq4", (0.3, 0.36, 0.43, 0.5, 0.6, 0.72)),
                       ("dq8", (0.3, 0.36, 0.43, 0.5, 0.6, 0.72))):
        pts = []
        for st in steps:
            for lam in (0.0, 0.005, 0.02, 0.05):
                if sch == "ecsq":
                    r, d = rd_point(W, F, "ecsq", st, lam)
                else:
                    TR, Q = (TR4, QID4) if sch == "dq4" else (TR8b, Q8b)
                    r, d = rd_point(W, F, "dq", st, lam, TR, Q)
                pts.append((r, d, st, lam))
                print(sch, "step %.3f lam %.3f rate %.4f mse %.6f  snr-dB %.3f" % (st, lam, r, d, -10 * math.log10(d)),
                      flush=True)
        curves[sch] = pts
    # rate at equal mse: interpolate log mse vs rate on each lower hull
    def hull(pts):
        pts = sorted(pts)
        h = []
        for p in pts:
            if not h or p[1] < h[-1][1]:
                h.append(p)
        return h

    for target in (2.6, 3.0, 3.4):
        line = []
        for sch, pts in curves.items():
            h = hull(pts)
            rs = np.array([p[0] for p in h])
            ld = np.log2([p[1] for p in h])
            line.append((sch, float(np.interp(target, rs, ld))))
        base = line[0][1]
        print("at %.1f b/w: " % target + "  ".join("%s log2mse %.4f (gain %.3f b/w eq.)" % (s, v, (base - v) / 2)
                                                  for s, v in line))
    json.dump({"curves": curves, "hmask": hm, "qmask": qm, "TR": TR8b.tolist(), "qid": Q8b.tolist()},
              open(DESIGN8, "w"))


if __name__ == "__main__":
    mode = sys.argv[1]
    procs = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    if mode == "design":
        design()
    elif mode == "sweep":
        sweep(sys.argv[2], sys.argv[3], [float(x) for x in sys.argv[4].split(",")],
              [float(x) for x in sys.argv[5].split(",")], procs)
    elif mode == "make":
        make(sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), procs)
