#!/usr/bin/env python3
"""pareto_summary.py <rdc.json>: rate saved at matched MSE using each scheme's Pareto frontier (min rate for mse<=D)."""
import json, sys
import numpy as np

def frontier(pts):
    P = sorted((r, m) for m, r in pts)  # by rate
    out, best = [], np.inf
    for r, m in P:
        if m < best:
            out.append((r, np.log(m))); best = m
    return np.array(out)

def rate_at(F, lm):
    # F: rate increasing, log mse decreasing. returns min rate reaching lm (interp), nan if unreachable
    if lm < F[:, 1].min():
        return np.nan
    return float(np.interp(-lm, -F[:, 1], F[:, 0]))


def main():
    d = json.load(open(sys.argv[1]))
    ref = "Z7"
    R0s = [2.6, 2.8, 3.0, 3.2, 3.4]
    acc = {}
    for t in d["tensors"]:
        F = {k: frontier(v) for k, v in t["pts"].items()}
        for R0 in R0s:
            lm = float(np.interp(R0, F[ref][:, 0], F[ref][:, 1]))
            for k in F:
                if k == ref:
                    continue
                r = rate_at(F[k], lm)
                a = acc.setdefault((R0, t["cls"], k), {"n": 0, "sv": 0.0, "nan": 0})
                if np.isnan(r):
                    a["nan"] += 1
                    continue
                a["n"] += t["n"]; a["sv"] += (R0 - r) * t["n"]
    for (R0, c, k), a in sorted(acc.items()):
        n = max(a["n"], 1)
        print(f"R0={R0} {c:6s} {k:5s} vs {ref}: n={a['n']:8d} saved {a['sv']/n:+.4f} b/w = {a['sv']/8/1e3:+.1f} KB  unreachable tensors {a['nan']}")


if __name__ == "__main__":
    main()
