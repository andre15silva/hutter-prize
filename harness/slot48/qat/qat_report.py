#!/usr/bin/env python3
"""qat_report.py <rung dir>: dq8 ladder QAT table. Per arm: strict in-sample bits/token, deployed b/w (bake48 stats),
odd/zero/+-7 per epoch. Then bytes at equal CE: each scheme's (CE, b/w) points joined linearly (and extrapolated
linearly beyond them, marked) and dq8's b/w compared with the scalar schemes' at dq8's own CE values."""
import glob
import json
import os
import sys

import numpy as np

R = sys.argv[1]
arms = []
for d in sorted(glob.glob(os.path.join(R, "*"))):
    st, res = os.path.join(d, "baked", "stats.json"), os.path.join(d, "strict", "results.jsonl")
    if os.path.basename(d).startswith("smoke") or not (os.path.exists(st) and os.path.exists(res)):
        continue
    s = json.load(open(st))
    ce = [json.loads(l) for l in open(res) if l.strip()][-1]["bits_per_tok"]
    arms.append({"arm": os.path.basename(d), "mode": s["mode"], "lam": s["lam"], "ce": ce, "bpw": s["final"]["bpw"],
                 "bytes": s["final"]["bytes"], "odd": s["final"]["odd"], "zero": s["final"]["zero"],
                 "pm7": s["final"]["pm7"], "epochs": s["epochs"]})
print("%-14s %10s %8s %10s %6s %6s %6s" % ("arm", "bits/tok", "b/w", "bytes", "odd", "zero", "+-7"))
for a in arms:
    print("%-14s %10.5f %8.4f %10.0f %6.3f %6.3f %6.3f" % (a["arm"], a["ce"], a["bpw"], a["bytes"], a["odd"], a["zero"], a["pm7"]))
print("\nper epoch (b/w, odd share):")
for a in arms:
    print("  %-14s " % a["arm"] + "  ".join("e%s %.3f/%.3f" % (e, v["bpw"], v["odd"]) for e, v in sorted(a["epochs"].items(), key=lambda x: int(x[0]))))


def bpw_at(mode, ce):
    pts = sorted((a["ce"], a["bpw"]) for a in arms if a["mode"] == mode)
    if len(pts) < 2:
        return None, None
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    inside = x[0] <= ce <= x[-1]
    if inside:
        return float(np.interp(ce, x, y)), True
    i = 0 if ce < x[0] else -2
    sl = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    return float(y[i] + sl * (ce - x[i])), False


out = {"arms": arms, "compare": []}
print("\ndq8 vs scalar at dq8's CE (negative = dq8 cheaper; * = scalar curve extrapolated):")
for a in arms:
    if a["mode"] != "dq8":
        continue
    e, ein = bpw_at("ecsq", a["ce"])
    row = {"arm": a["arm"], "ce": a["ce"], "dq8_bpw": a["bpw"], "ecsq_bpw": e, "ecsq_inside": ein}
    c1 = [x for x in arms if x["mode"] == "c1"]
    print("  %s CE %.5f: dq8 %.4f  ecsq %s%s" % (a["arm"], a["ce"], a["bpw"], "%.4f" % e if e is not None else "-",
                                                "" if ein else "*") + ("  diff %+.4f b/w" % (a["bpw"] - e) if e is not None else ""))
    out["compare"].append(row)
for c in [x for x in arms if x["mode"] == "c1"]:
    e, ein = bpw_at("ecsq", c["ce"])
    d, din = bpw_at("dq8", c["ce"])
    print("  c1 %s CE %.5f b/w %.4f | ecsq at that CE %s%s | dq8 at that CE %s%s" % (
        c["arm"], c["ce"], c["bpw"], "%.4f" % e if e is not None else "-", "" if ein else "*",
        "%.4f" % d if d is not None else "-", "" if din else "*"))
    out["c1"] = {"arm": c["arm"], "ce": c["ce"], "bpw": c["bpw"], "ecsq_bpw_at_ce": e, "dq8_bpw_at_ce": d,
                 "ecsq_inside": ein, "dq8_inside": din}
json.dump(out, open(os.path.join(R, "report.json"), "w"), indent=1)
