#!/usr/bin/env python3
"""Slot 45 M3a report: per-group split of the quantisation gap from qeval45's results.jsonl.

q45_report.py RESULTS.jsonl > report.txt ; writes RESULTS.summary.json next to it
dCE in bits/token on the eval sample (s33-k40, stride as run); dS = 0.765 dCE 487,298,491 / 8 + 2 dC (MB of S),
dC from the order-0 entropy of the group's codes (an estimate: the NP2 coder is within ~1-3 % of it, slot 03).
"""
import json
import sys

MBPB = 0.765 * 487_298_491 / 8 / 1e6
R = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
V = {r["name"]: r for r in R}
b0 = V["B_strict"]["bits_per_tok"]
print("reference B_strict %.5f bits/tok on %d positions (stride %d)" % (b0, V["B_strict"]["n_scored"], V["B_strict"]["eval_stride"]))
for k in ("P_float", "B_alldeq", "B_allfine", "B_aqoff", "P_ptq_all"):
    if k in V:
        d = V[k]["bits_per_tok"] - b0
        print("%-10s %.5f  d %+.5f  (%+.2f MB of S at s=0.765)" % (k, V[k]["bits_per_tok"], d, d * MBPB))
groups = [n[len("B_deq_"):] for n in V if n.startswith("B_deq_")]
rows = []
for g in groups:
    deq = V.get("B_deq_" + g); fine = V.get("B_fine_" + g); ptq = None
    gs = list(deq["groups"].values())[0] if deq else None
    row = {"group": g, "n_weights": gs["n_weights"], "code_bytes": gs["code_bytes"],
           "d_deq": deq["bits_per_tok"] - b0}
    if fine:
        fg = list(fine["groups"].values())[0]
        row["d_fine"] = fine["bits_per_tok"] - b0
        row["dC_fine"] = fg["code_bytes"] - fg["before"]["code_bytes"]
        row["dS_fine_MB"] = row["d_fine"] * MBPB + 2 * row["dC_fine"] / 1e6
        row["bits_per_tok_per_KB"] = row["d_fine"] / (row["dC_fine"] / 1e3)
    rows.append(row)
print("\n| group | weights | code KB | deq dCE | deq dS MB | fine dCE | fine +KB/copy | fine dS MB (2 copies) | dCE per stored KB |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in rows:
    print("| %s | %d | %.1f | %+.5f | %+.3f | %+.5f | %.1f | %+.3f | %+.2e |" % (
        r["group"], r["n_weights"], r["code_bytes"] / 1e3, r["d_deq"], r["d_deq"] * MBPB, r.get("d_fine", 0),
        r.get("dC_fine", 0) / 1e3, r.get("dS_fine_MB", 0), r.get("bits_per_tok_per_KB", 0)))
sd = sum(r["d_deq"] for r in rows)
print("\nsum of single-group deq dCE %+.5f (all-deq %+.5f); sum of single-group fine dCE %+.5f (all-fine %+.5f)" % (
    sd, V.get("B_alldeq", {}).get("bits_per_tok", b0) - b0, sum(r.get("d_fine", 0) for r in rows),
    V.get("B_allfine", {}).get("bits_per_tok", b0) - b0))
# aggregated by type
agg = {}
for r in rows:
    t = r["group"][3:] if r["group"].startswith("L") else r["group"]
    a = agg.setdefault(t, {"n": 0, "deq": 0, "fine": 0, "dC": 0, "C": 0})
    a["n"] += r["n_weights"]; a["deq"] += r["d_deq"]; a["fine"] += r.get("d_fine", 0); a["dC"] += r.get("dC_fine", 0)
    a["C"] += r["code_bytes"]
print("\n| type | weights | code KB | sum deq dCE | sum fine dCE | fine +KB/copy | fine dS MB |")
print("|---|---:|---:|---:|---:|---:|---:|")
for t, a in agg.items():
    print("| %s | %d | %.0f | %+.5f | %+.5f | %.0f | %+.3f |" % (t, a["n"], a["C"] / 1e3, a["deq"], a["fine"], a["dC"] / 1e3,
                                                          a["fine"] * MBPB + 2 * a["dC"] / 1e6))
pt = [(n[6:], V[n]["bits_per_tok"]) for n in V if n.startswith("P_ptq_") and n != "P_ptq_all"]
if pt and "P_float" in V:
    pf = V["P_float"]["bits_per_tok"]
    print("\nPTQ of parent2, one group quantised (others float), d vs parent2 float %.5f:" % pf)
    for n, b in pt:
        print("  %-8s %+.5f" % (n, b - pf))
best = sorted([r for r in rows if "dS_fine_MB" in r], key=lambda r: r["dS_fine_MB"])[:8]
print("\nbest +1-bit allocations (dS MB, negative = pays): " + ", ".join("%s %+.3f" % (r["group"], r["dS_fine_MB"]) for r in best))
json.dump({"rows": rows, "agg": agg, "ref": b0}, open(sys.argv[1].replace(".jsonl", ".summary.json"), "w"), indent=1)
