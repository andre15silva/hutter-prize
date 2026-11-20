#!/usr/bin/env python3
"""lattice_rd.py <model.tch> <out.json>: slot 23, rate-distortion of scalar vs lattice weight codes.

For every 2-D weight tensor with >= 4096 elements (the matrices the deployed model quantises), rows are normalised by
their RMS (the row scale is side information common to every scheme), cut into groups of 8 consecutive weights
along the input dimension, and quantised with
  Z   : scalar uniform grid (the shipped form, no clamp here: pure RD comparison),
  D4  : checkerboard lattice {x in Z^4: sum even}, 2 blocks of 4,
  E8  : Gosset lattice, coded in the integer form 2E8 = {y in Z^8: all same parity, sum = 0 mod 4},
each at a sweep of scales. Rate = static order-0 code: per tensor histogram p(v) of the integer coordinate values;
a lattice point is coded coordinate by coordinate with p restricted (and renormalised) to the values the lattice
allows given the earlier coordinates (parity / sum mod 4). The same estimator is used for every scheme, so the
comparison at matched MSE is fair; it is a real, decodable code (plus a histogram per tensor, same for all).
Distortion = MSE of the normalised weights. Output: per tensor and scheme, (scale, rate bits/w, mse) points and the
rate saved vs Z at Z's rate ~R0 (interpolated in log-MSE).
"""
import json
import sys

import numpy as np
import torch


def near_Z(x):
    return np.rint(x)


def near_D(x):
    """nearest point of D_n (rows of x): round, fix parity by re-rounding the worst coordinate"""
    f = np.rint(x)
    odd = (f.sum(axis=1) % 2) != 0
    if odd.any():
        xo, fo = x[odd], f[odd]
        err = xo - fo
        i = np.argmax(np.abs(err), axis=1)
        r = np.arange(len(i))
        e = err[r, i]
        fo[r, i] += np.where(e >= 0, 1.0, -1.0)
        f[odd] = fo
    return f


def near_E8(x):
    a = near_D(x)
    b = near_D(x - 0.5) + 0.5
    da = ((x - a) ** 2).sum(1)
    db = ((x - b) ** 2).sum(1)
    return np.where((da <= db)[:, None], a, b)


def code_bits(ints, constraint):
    """static order-0 cost (bits) of integer coordinate vectors under a lattice constraint.
    ints: (N, k) int array. constraint in {'Z','D','E8'} (E8 in 2E8 integer form)."""
    v = ints.ravel()
    lo = v.min()
    cnt = np.bincount(v - lo).astype(np.float64)
    p = cnt / cnt.sum()
    vals = np.arange(len(p)) + lo
    with np.errstate(divide="ignore"):
        lp = np.log2(np.maximum(p, 1e-300))
    N, k = ints.shape
    idx = ints - lo
    if constraint == "Z":
        return -lp[idx].sum()
    if constraint == "D":
        bits = -lp[idx[:, :-1]].sum()
        par = (ints[:, :-1].sum(1)) % 2  # last coord must have this parity
        pe = p[(vals % 2) == 0].sum()
        po = 1.0 - pe
        norm = np.where(par == 0, pe, po)
        bits += -(lp[idx[:, -1]] - np.log2(norm)).sum()
        return bits
    if constraint == "E8":
        par = ints[:, 0] % 2
        pe = p[(vals % 2) == 0].sum()
        po = 1.0 - pe
        bits = -lp[idx[:, 0]].sum()
        normp = np.where(par == 0, pe, po)
        bits += -(lp[idx[:, 1:-1]].sum(1) - (k - 2) * np.log2(normp)).sum()
        # last: value = -(sum of first 7) mod 4
        res = (-ints[:, :-1].sum(1)) % 4
        pm = np.array([p[(vals % 4) == r].sum() for r in range(4)])
        bits += -(lp[idx[:, -1]] - np.log2(pm[res])).sum()
        return bits
    raise ValueError(constraint)


def quantise(xn, scheme, s):
    """xn: (N, 8) normalised groups; scale s = lattice step (weight = s * lattice point). returns (mse, bits)"""
    y = xn / s
    if scheme == "Z":
        q = near_Z(y)
        ints = q.astype(np.int64)
        bits = code_bits(ints, "Z")
    elif scheme == "D4":
        q = near_D(y.reshape(-1, 4)).reshape(-1, 8)
        ints = q.astype(np.int64).reshape(-1, 4)
        bits = code_bits(ints, "D")
    elif scheme == "E8":
        q = near_E8(y)
        ints = np.rint(2 * q).astype(np.int64)
        bits = code_bits(ints, "E8")
    else:
        raise ValueError(scheme)
    mse = ((y - q) ** 2).mean() * s * s
    return mse, bits / xn.size


# lattice volumes per dimension (point density): Z 1, D4 2^(1/4), E8 1 (det 1)
VOL = {"Z": 1.0, "D4": 2 ** 0.25, "E8": 1.0}


def main():
    sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    if not isinstance(sd, dict) or "embedding.weight" not in sd:
        sd = sd.get("model", sd)
    R0s = [2.8, 3.0, 3.2, 3.5, 4.0]
    out = {"tensors": [], "R0": R0s}
    tot = {r: {"n": 0, "D4": 0.0, "E8": 0.0} for r in R0s}
    for name, w in sd.items():
        if not hasattr(w, "dim") or w.dim() != 2 or w.numel() < 4096 or w.shape[1] % 8:
            continue
        a = w.float().numpy().astype(np.float64)
        rms = np.sqrt((a ** 2).mean(1, keepdims=True)) + 1e-12
        xn = (a / rms).reshape(-1, 8)
        rec = {"name": name, "shape": list(a.shape), "n": int(a.size), "pts": {}}
        for scheme in ("Z", "D4", "E8"):
            pts = []
            for d in np.exp(np.linspace(np.log(0.03), np.log(1.2), 28)):
                s = d * VOL[scheme] ** -1  # same point density at equal d
                mse, r = quantise(xn, scheme, s)
                pts.append((float(s), float(r), float(mse)))
            rec["pts"][scheme] = pts
        # rate saved at matched MSE, at the MSE where Z has rate R0
        Z = np.array(rec["pts"]["Z"])
        rec["saved"] = {}
        for R0 in R0s:
            # Z rate decreasing in s; interpolate log mse at rate R0
            order = np.argsort(Z[:, 1])
            lm0 = np.interp(R0, Z[order, 1], np.log(Z[order, 2]))
            sv = {}
            for scheme in ("D4", "E8"):
                L = np.array(rec["pts"][scheme])
                o2 = np.argsort(np.log(L[:, 2]))
                rl = np.interp(lm0, np.log(L[o2, 2]), L[o2, 1])
                sv[scheme] = float(R0 - rl)
                tot[R0][scheme] += sv[scheme] * a.size
            tot[R0]["n"] += a.size
            rec["saved"][str(R0)] = sv
        out["tensors"].append(rec)
        print(name, a.shape, {k: {s: round(x, 4) for s, x in v.items()} for k, v in rec["saved"].items()}, flush=True)
    out["total"] = {str(r): {"n": t["n"], "D4_bits_per_w": t["D4"] / t["n"], "E8_bits_per_w": t["E8"] / t["n"],
                             "D4_bytes": t["D4"] / 8, "E8_bytes": t["E8"] / 8} for r, t in tot.items()}
    print(json.dumps(out["total"], indent=1))
    json.dump(out, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
