#!/usr/bin/env python3
"""lattice_rd_clamped.py <model.tch> <out.json>: slot 23, variant with D4 also in the shipped range [-7,7] (no kernel, C1 or NP2-range change).

Integer codes must fit the shipped kernels: dense int8 arenas take |w| <= 8 with no change (16-bit maddubs bound
8*2*255*8 = 32640); the sparse nibble arenas (mlp.down, prior_embedding) take [-8,7] with a changed bias constant.
Schemes (rows normalised by RMS, groups of 4 along the input dim):
  Z7  : scalar, clip to [-7,7] (shipped range)
  Z8  : scalar, clip to the deployable range of the site (fair scalar control for the wider range)
  D4  : checkerboard lattice in the same deployable range (valid in-box point: clip, round, parity fix toward the box)
Rate = static order-0 code with lattice constraint (as lattice_rd.py). Saved bits/w of D4 vs Z7 and vs Z8 at matched
MSE, at the MSE where Z7 has rate R0.
"""
import json, sys
import numpy as np, torch
sys.path.insert(0, ".")
from lattice_rd import code_bits

SPARSE = ("mlp.down", "prior_embedding")


def q_Z(y, lo, hi):
    return np.clip(np.rint(y), lo, hi)


def q_D4(y, lo, hi):
    yc = np.clip(y, lo, hi)
    f = np.clip(np.rint(yc), lo, hi)
    odd = (f.sum(1) % 2) != 0
    if odd.any():
        yo, fo = yc[odd], f[odd]
        err = yo - fo
        i = np.argmax(np.abs(err), 1)
        r = np.arange(len(i))
        step = np.where(err[r, i] >= 0, 1.0, -1.0)
        cand = fo[r, i] + step
        bad = (cand > hi) | (cand < lo)
        cand = np.where(bad, fo[r, i] - step, cand)
        fo[r, i] = cand
        f[odd] = fo
    return f


def run(xn, scheme, d, lo, hi):
    s = d * (2 ** -0.25 if scheme == "D4" else 1.0)
    y = xn / s
    if scheme == "D4":
        q = q_D4(y, lo, hi)
        bits = code_bits(q.astype(np.int64), "D")
    else:
        q = q_Z(y, lo, hi)
        bits = code_bits(q.astype(np.int64), "Z")
    return float(((y - q) ** 2).mean() * s * s), float(bits / xn.size)


def main():
    sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    R0s = [2.8, 3.0, 3.2, 3.4, 3.6]
    tot = {}
    recs = []
    for name, w in sd.items():
        if not hasattr(w, "dim") or w.dim() != 2 or w.numel() < 4096 or w.shape[1] % 4:
            continue
        cls = "sparse" if any(k in name for k in SPARSE) else "dense"
        lo, hi = (-7, 7)
        a = w.float().numpy().astype(np.float64)
        xn = (a / (np.sqrt((a ** 2).mean(1, keepdims=True)) + 1e-12)).reshape(-1, 4)
        ds = np.exp(np.linspace(np.log(0.05), np.log(1.5), 36))
        pts = {"Z7": [run(xn, "Z", d, -7, 7) for d in ds], "Z8": [run(xn, "Z", d, lo, hi) for d in ds],
               "D4": [run(xn, "D4", d, lo, hi) for d in ds]}
        rec = {"name": name, "n": int(a.size), "cls": cls, "pts": pts, "saved": {}}
        Z7 = np.array(pts["Z7"])
        for R0 in R0s:
            o = np.argsort(Z7[:, 1])
            if R0 > Z7[:, 1].max():
                continue
            lm0 = np.interp(R0, Z7[o, 1], np.log(Z7[o, 0]))
            rate = {}
            for k in ("Z8", "D4"):
                L = np.array(pts[k])
                # rate as function of log mse: use the monotone (decreasing-mse) part
                o2 = np.argsort(np.log(L[:, 0]))
                rate[k] = float(np.interp(lm0, np.log(L[o2, 0]), L[o2, 1]))
            sv = {"D4_vs_Z7": R0 - rate["D4"], "D4_vs_Z8": rate["Z8"] - rate["D4"], "Z8_vs_Z7": R0 - rate["Z8"]}
            rec["saved"][str(R0)] = sv
            t = tot.setdefault(f"{R0}|{cls}", {"n": 0, "D4_vs_Z7": 0.0, "D4_vs_Z8": 0.0, "Z8_vs_Z7": 0.0})
            t["n"] += a.size
            for k, v in sv.items():
                t[k] += v * a.size
        recs.append(rec)
        print(name, cls, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in rec["saved"].items()}, flush=True)
    summ = {k: {"n": t["n"], **{kk: t[kk] / t["n"] for kk in ("D4_vs_Z7", "D4_vs_Z8", "Z8_vs_Z7")},
                "D4_vs_Z7_bytes": t["D4_vs_Z7"] / 8, "D4_vs_Z8_bytes": t["D4_vs_Z8"] / 8} for k, t in tot.items()}
    print(json.dumps(summ, indent=1))
    json.dump({"tensors": recs, "total": summ}, open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
