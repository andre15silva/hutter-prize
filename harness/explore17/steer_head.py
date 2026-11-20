#!/usr/bin/env python3
"""steer_head.py <capture.npz> <strict.tch> <out.json> [--rows N] [--variants ...]   (slot 17)

Oracle per-document side information at the transformer's HEAD, on the frozen shipped model.
Input: slot 07's capture (frozen strict model, stream order): x = final AttnRes read before the last rms_norm,
y = target, prior = PPMd distribution, lpy = log p(target) of the strict head, doc = document id.

Head (as replayed in slot 07's fwsim.py, float path without the int8 activation rounding):
  xn = (x+z)/rms(x+z); lg = 15 tanh(U xn / 15); w = softplus(plm.xn + 0.54132 + dw);
  lg += w (c - mean c), c = max(log prior, -12); lg = lg*exp(t) + b
Per document the encoder picks the parameters that minimise that document's code length (it knows the document);
they would be sent as side information. Variants: temp (t), pw (dw), tp (t, dw), lbias (b, 208), z (z, 192).
For each variant: continuous optimum per doc (L-BFGS), then a two-part code: parameters quantised with step delta
(per-dimension scale = across-doc std of the optimum), cost = empirical entropy of the quantised integers pooled per
dimension over all docs (static code, table cost ignored), gain re-measured at the quantised values. Net = gain - cost.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch

LN2 = math.log(2.0)
C0 = 0.5413248546129181


def head_nll(x, y, cc, U, plm, z=None, dw=None, t=None, b=None):
    """sum of -log p(y) in nats over rows (float64)"""
    if z is not None:
        x = x + z
    rms = torch.sqrt((x * x).mean(1, keepdim=True))
    xn = x / rms
    lg = 15.0 * torch.tanh((xn @ U.T) / 15.0)
    s = xn @ plm + C0
    if dw is not None:
        s = s + dw
    w = torch.nn.functional.softplus(s)
    lg = lg + w[:, None] * cc
    if t is not None:
        lg = lg * torch.exp(t)
    if b is not None:
        lg = lg + b
    return torch.nn.functional.cross_entropy(lg, y, reduction="sum")


VARS = {"temp": [("t", ())], "pw": [("dw", ())], "tp": [("t", ()), ("dw", ())],
        "lbias": [("b", (208,))], "z": [("z", (192,))]}


def unpack(var, theta):
    out, k = {}, 0
    for name, shp in VARS[var]:
        n = int(np.prod(shp)) if shp else 1
        out[name] = theta[k:k + n].reshape(shp) if shp else theta[k]
        k += n
    return out


def nparams(var):
    return sum(int(np.prod(s)) if s else 1 for _, s in VARS[var])


def optimise(var, x, y, cc, U, plm, iters=60, basis=None, off=None):
    """basis (full x r): parameters = off + basis @ th"""
    r = nparams(var) if basis is None else basis.shape[1]
    th = torch.zeros(r, dtype=torch.float64, requires_grad=True)

    def full(t):
        f = t if basis is None else basis @ t
        return f if off is None else f + off
    opt = torch.optim.LBFGS([th], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe", tolerance_grad=1e-9,
                            tolerance_change=1e-12, history_size=20)

    def closure():
        opt.zero_grad()
        l = head_nll(x, y, cc, U, plm, **unpack(var, full(th)))
        l.backward()
        return l
    opt.step(closure)
    with torch.no_grad():
        return th.detach().clone(), float(head_nll(x, y, cc, U, plm, **unpack(var, full(th))))


def two_part(var, th, idx, starts, ends, X, Y, CC, U, plm, base, deltas, basis=None, off=None):
    """quantise th[idx] (coefficients), entropy cost pooled per dim over idx, gain re-measured"""
    th = th[idx]
    scale = th.std(0) + 1e-12
    rows, best = [], None
    for dl in deltas:
        q = np.rint(th / (scale * dl)).astype(np.int64)
        cost = 0.0
        for j in range(q.shape[1]):
            _, cnt = np.unique(q[:, j], return_counts=True)
            cost += float(-(cnt * np.log2(cnt / cnt.sum())).sum())
        thq = torch.from_numpy(q * (scale * dl))
        gain = 0.0
        with torch.no_grad():
            for k, i in enumerate(idx):
                s, e = starts[i], ends[i]
                f = thq[k] if basis is None else basis @ thq[k]
                if off is not None:
                    f = f + off
                gain += (base[i] - float(head_nll(X[s:e], Y[s:e], CC[s:e], U, plm, **unpack(var, f)))) / LN2
        r = {"delta": dl, "gain_bits": gain, "cost_bits": cost, "net_bits": gain - cost}
        rows.append(r)
        if best is None or r["net_bits"] > best["net_bits"]:
            best = r
    return rows, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("state")
    ap.add_argument("out")
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--variants", default="temp,pw,tp,lbias,z")
    ap.add_argument("--deltas", default="0.125,0.25,0.5,1,2,4")
    a = ap.parse_args()
    torch.set_num_threads(int(__import__("os").environ.get("SLURM_CPUS_PER_TASK", "1")))
    t0 = time.time()
    cap = np.load(a.capture)
    n = int(len(cap["y"])) if not a.rows else a.rows
    X = torch.from_numpy(cap["x"][:n].astype(np.float64))
    Y = torch.from_numpy(cap["y"][:n].astype(np.int64))
    P = cap["prior"][:n].astype(np.float32)
    LPY = cap["lpy"][:n].astype(np.float64)
    DOC = cap["doc"][:n]
    c = np.maximum(np.log(np.maximum(P, 1.17549435e-38)), -12.0)
    CC = torch.from_numpy((c - c.mean(1, keepdims=True)).astype(np.float64))
    del P, c
    sd = torch.load(a.state, map_location="cpu", weights_only=True)
    U = sd["unembedding.weight"].double()
    plm = sd["logit_mixing_head.weight"].double().reshape(-1)
    # document segments (contiguous in stream order)
    cut = np.flatnonzero(np.diff(DOC) != 0) + 1
    starts = np.concatenate([[0], cut])
    ends = np.concatenate([cut, [n]])
    if a.rows:   # drop a possibly truncated last doc
        starts, ends = starts[:-1], ends[:-1]
    with torch.no_grad():
        base_all = float(head_nll(X, Y, CC, U, plm))
    res = {"capture": a.capture, "rows": n, "docs": len(starts), "load_s": time.time() - t0,
           "strict_bits": float(-LPY.sum() / LN2), "float_head_bits": base_all / LN2}
    print(json.dumps(res), flush=True)
    base = np.zeros(len(starts))
    with torch.no_grad():
        for i, (s, e) in enumerate(zip(starts, ends)):
            base[i] = float(head_nll(X[s:e], Y[s:e], CC[s:e], U, plm))
    lens = ends - starts
    res["doc_rows_mean"] = float(lens.mean())
    res["doc_rows_median"] = float(np.median(lens))
    res["variants"] = {}
    for var in a.variants.replace(":", ",").split(","):
        tv = time.time()
        th = np.zeros((len(starts), nparams(var)))
        opt_nll = np.zeros(len(starts))
        for i, (s, e) in enumerate(zip(starts, ends)):
            t_, l_ = optimise(var, X[s:e], Y[s:e], CC[s:e], U, plm)
            th[i] = t_.numpy()
            opt_nll[i] = l_
        oracle_gain = float((base - opt_nll).sum() / LN2)
        scale = th.std(0) + 1e-12
        deltas = [float(v) for v in a.deltas.split(",")]
        best = None
        rows = []
        for dl in deltas:
            q = np.rint(th / (scale * dl)).astype(np.int64)
            cost = 0.0
            for j in range(q.shape[1]):
                _, cnt = np.unique(q[:, j], return_counts=True)
                p = cnt / cnt.sum()
                cost += float(-(cnt * np.log2(p)).sum())
            thq = torch.from_numpy(q * (scale * dl))
            qn = np.zeros(len(starts))
            with torch.no_grad():
                for i, (s, e) in enumerate(zip(starts, ends)):
                    qn[i] = float(head_nll(X[s:e], Y[s:e], CC[s:e], U, plm, **unpack(var, thq[i])))
            gain = float((base - qn).sum() / LN2)
            r = {"delta": dl, "gain_bits": gain, "cost_bits": cost, "net_bits": gain - cost}
            rows.append(r)
            if best is None or r["net_bits"] > best["net_bits"]:
                best = r
        tot = float(base.sum() / LN2)
        res["variants"][var] = {"oracle_gain_bits": oracle_gain, "oracle_gain_frac": oracle_gain / tot,
                                "quantised": rows, "best": best, "best_net_frac": best["net_bits"] / tot,
                                "secs": time.time() - tv}
        print(var, json.dumps(res["variants"][var]), flush=True)
        if nparams(var) > 8 and len(starts) >= 20:
            ev = np.arange(0, len(starts), 2)
            od = np.arange(1, len(starts), 2)
            tot_od = float(base[od].sum() / LN2)
            mean = torch.from_numpy(th[ev].mean(0))
            g_glob = 0.0
            with torch.no_grad():
                for i in od:
                    s, e = starts[i], ends[i]
                    g_glob += (base[i] - float(head_nll(X[s:e], Y[s:e], CC[s:e], U, plm, **unpack(var, mean)))) / LN2
            nomean = __import__("os").environ.get("S17_NOMEAN") == "1"
            if nomean:   # basis from the UNCENTRED even-doc optima, no global offset, gains vs no side info
                _, _, vt = np.linalg.svd(th[ev], full_matrices=False)
                mean = None
            else:
                _, _, vt = np.linalg.svd(th[ev] - th[ev].mean(0), full_matrices=False)
            lr = {"odd_docs": len(od), "odd_bits": tot_od, "global_mean_gain_bits": g_glob,
                  "global_mean_gain_frac": g_glob / tot_od, "ranks": {}}
            base_g = base.copy()   # per-doc gains measured on top of the global mean (free: ships once)
            with torch.no_grad():
                for i in (od if mean is not None else []):
                    s, e = starts[i], ends[i]
                    base_g[i] = float(head_nll(X[s:e], Y[s:e], CC[s:e], U, plm, **unpack(var, mean)))
            for r in ((1, 2, 4, 8) if nomean else (1, 2, 4, 8, 16, 32)):
                B = torch.from_numpy(vt[:r].T.copy())
                cth = np.zeros((len(starts), r))
                for i in od:
                    s, e = starts[i], ends[i]
                    cth[i] = optimise(var, X[s:e], Y[s:e], CC[s:e], U, plm, basis=B, off=mean)[0].numpy()
                rows_r, best_r = two_part(var, cth, od, starts, ends, X, Y, CC, U, plm, base_g, deltas, basis=B, off=mean)
                lr["ranks"][r] = {"best": best_r, "best_net_frac": best_r["net_bits"] / tot_od, "all": rows_r}
                print(var, "rank", r, json.dumps(lr["ranks"][r]["best"]), "frac %.6f" % lr["ranks"][r]["best_net_frac"],
                      flush=True)
            res["variants"][var]["lowrank_crossfit"] = lr
            json.dump(res, open(a.out, "w"), indent=1)
        json.dump(res, open(a.out, "w"), indent=1)
    res["total_bits_float_head"] = float(base.sum() / LN2)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
