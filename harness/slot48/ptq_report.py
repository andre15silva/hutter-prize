#!/usr/bin/env python3
"""ptq_report.py <ptq dir>: step 2 table. CE (qeval48, s33-k40 stride 2) vs coded bytes (dq48 rate model) per scheme;
CE of each scheme interpolated (linear in bytes, on its lower hull) at common byte targets; DQ - ECSQ at equal bytes."""
import json
import os
import sys

import numpy as np

D = sys.argv[1]
N = 487_298_491
res = {}
for ln in open(os.path.join(D, "eval", "results.jsonl")):
    d = json.loads(ln)
    res[d["name"]] = d
fl = res["P_float"]["bits_per_tok"]
rows = []
for n, d in res.items():
    if n == "P_float":
        continue
    st = json.load(open(os.path.join(D, n + ".json")))
    h = np.array(st["hist"], float)
    lv = np.abs(np.arange(-7, 8))
    rows.append({"name": n, "scheme": st["scheme"], "alpha": st["alpha"], "lam": st["lam"], "bytes": st["rate_bytes"],
                 "pred_Mbit": st["pred_loss_bits"] / 1e6, "bits_per_tok": d["bits_per_tok"],
                 "d_float": d["bits_per_tok"] - fl, "odd": float(h[lv % 2 == 1].sum() / h.sum()),
                 "zero": float(h[7] / h.sum()), "pm7": float(h[[0, 14]].sum() / h.sum())})
rows.sort(key=lambda r: (r["scheme"], -r["bytes"]))
print("P_float %.6f" % fl)
print("%-18s %8s %10s %9s %9s %6s %6s %6s" % ("variant", "bytes", "bits/tok", "vs float", "pred Mb", "odd", "zero", "+-7"))
for r in rows:
    print("%-18s %8.0f %10.6f %9.4f %9.1f %6.3f %6.3f %6.3f" % (r["name"], r["bytes"], r["bits_per_tok"], r["d_float"],
                                                                r["pred_Mbit"], r["odd"], r["zero"], r["pm7"]))


def hull(pts):
    """lower-left hull of (bytes, ce): keep points not dominated (fewer bytes and lower ce)"""
    pts = sorted(pts)
    out = []
    for b, c in pts:          # bytes ascending: keep a point only if it beats every cheaper point
        if not out or c < out[-1][1]:
            out.append((b, c))
    return out


curves = {}
for sch in sorted(set(r["scheme"] for r in rows)):
    curves[sch] = hull([(r["bytes"], r["bits_per_tok"]) for r in rows if r["scheme"] == sch])
print()
for s, c in curves.items():
    print(s, "hull:", ", ".join("(%.0f, %.5f)" % p for p in c))
targets = [2.8e6, 2.9e6, 3.0e6, 3.1e6, 3.2e6, 3.3e6, 3.4e6]
out = {"rows": rows, "float": fl, "at": {}}
print()
print("CE at equal bytes (interpolated on each hull; '-' = outside the scheme's measured range)")
print("%-10s" % "bytes" + "".join("%12s" % s for s in curves) + "   dq8-ecsq   dq4-ecsq   dS(dq8-ecsq) MB s=0.765/0.5")
for t in targets:
    vals = {}
    for s, c in curves.items():
        b = [p[0] for p in c]
        if min(b) <= t <= max(b):
            vals[s] = float(np.interp(t, b, [p[1] for p in c]))
    line = "%-10.0f" % t + "".join("%12s" % ("%.5f" % vals[s] if s in vals else "-") for s in curves)
    d8 = vals["dq8"] - vals["ecsq"] if "dq8" in vals and "ecsq" in vals else None
    d4 = vals["dq4"] - vals["ecsq"] if "dq4" in vals and "ecsq" in vals else None
    line += "   %8s   %8s" % ("%.5f" % d8 if d8 is not None else "-", "%.5f" % d4 if d4 is not None else "-")
    if d8 is not None:
        line += "   %.3f / %.3f" % (0.765 * d8 * N / 8 / 1e6, 0.5 * d8 * N / 8 / 1e6)
    print(line)
    out["at"][str(int(t))] = {"ce": vals, "dq8_minus_ecsq": d8, "dq4_minus_ecsq": d4}
json.dump(out, open(os.path.join(D, "report.json"), "w"), indent=1)
