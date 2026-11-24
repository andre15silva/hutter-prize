#!/usr/bin/env python3
"""Slot 45 M3a: parent2 PTQ split per group and value of +1 bit per group (runs 18455214 + 18455332)."""
import json
import sys

MB = 0.765 * 487_298_491 / 8 / 1e6
R = {}
for f in sys.argv[1:]:
    for l in open(f):
        r = json.loads(l); R.setdefault(r["name"], r)
pf = R["P_float"]["bits_per_tok"]; st = R["B_strict"]["bits_per_tok"]
print("parent2 float %.5f, p2l2x20 strict %.5f (QAT gap %.5f = %.2f MB); PTQ +-7 all %+.5f; PTQ +-15 all %+.5f" % (
    pf, st, st - pf, (st - pf) * MB, R["P_ptq_all"]["bits_per_tok"] - pf, R["P_q15_all"]["bits_per_tok"] - pf))
rows = {}
for n, r in R.items():
    if n.startswith("P_ptq_") and n != "P_ptq_all":
        g = n[6:]
        rows[g] = {"ptq7": r["bits_per_tok"] - pf, "n": sum(v["n_weights"] for v in r["groups"].values()) if False else None}
# weights per group from run-1 deq stats
for n, r in R.items():
    if n.startswith("B_deq_"):
        g = n[6:]; gs = list(r["groups"].values())[0]
        if g in rows:
            rows[g]["n"] = gs["n_weights"]; rows[g]["code_KB"] = gs["code_bytes"] / 1e3
lay = {g: v for g, v in rows.items() if g.startswith("L") or g in ("emb", "head")}
tot = sum(v["ptq7"] for v in lay.values())
print("sum of single-group PTQ losses %.5f (all at once %.5f)" % (tot, R["P_ptq_all"]["bits_per_tok"] - pf))
print("\n| group | weights | p2l2x20 code KB | PTQ loss (bits/tok) | share | per 100 k weights |")
print("|---|---:|---:|---:|---:|---:|")
for g, v in sorted(lay.items(), key=lambda x: -x[1]["ptq7"] / x[1]["n"]):
    print("| %s | %d | %.1f | %+.5f | %.1f %% | %.5f |" % (g, v["n"], v["code_KB"], v["ptq7"], 100 * v["ptq7"] / tot, 1e5 * v["ptq7"] / v["n"]))
print("\nvalue of +1 bit per group (PTQ +-15 vs +-7, others float); the QAT gap is %.3f of the PTQ gap" % ((st - pf) / (R["P_ptq_all"]["bits_per_tok"] - pf)))
print("| group | PTQ7 | PTQ15 | gain of +1 bit | gain MB (PTQ) | +KB/copy | net MB if PTQ-scale | net MB if QAT keeps the PTQ ratio |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
ratio = (st - pf) / (R["P_ptq_all"]["bits_per_tok"] - pf)
out = []
for n, r in R.items():
    if n.startswith("P_q15_") and n != "P_q15_all":
        g = n[6:]; d15 = r["bits_per_tok"] - pf; d7 = R["P_ptq_" + g]["bits_per_tok"] - pf
        grid = [v for v in r["groups"].values() if "before" in v][0]
        dC = grid["code_bytes"] - grid["before"]["code_bytes"]
        gain = (d7 - d15) * MB
        out.append((g, d7, d15, gain, dC))
        print("| %s | %+.5f | %+.5f | %+.5f | %.3f | %.1f | %+.3f | %+.3f |" % (g, d7, d15, d7 - d15, gain, dC / 1e3,
              -gain + 2 * dC / 1e6, -gain * ratio + 2 * dC / 1e6))
json.dump({"rows": rows, "q15": out, "ratio": ratio}, open("ptq_report.json", "w"), indent=1)
