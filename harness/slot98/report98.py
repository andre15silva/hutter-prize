#!/usr/bin/env python3
"""report98.py <run dir>: tables of slot 98's CPU screen from prep.json, eval.json, bytes.jsonl, diag.jsonl"""
import json
import os
import sys

R = sys.argv[1]
prep = json.load(open(os.path.join(R, "prep.json")))
ev = json.load(open(os.path.join(R, "eval.json")))
by = {}
for l in open(os.path.join(R, "bytes.jsonl")):
    r = json.loads(l)
    by[r["variant"]] = r["bytes"]
dg = {}
if os.path.exists(os.path.join(R, "diag.jsonl")):
    for l in open(os.path.join(R, "diag.jsonl")):
        r = json.loads(l)
        dg[r["variant"]] = r
B0 = by["base"]
G0 = dg.get("base", {}).get("gates_only")
N8 = 487298491 / 8
PIV = 24 * 172.277 / 8      # ordered pivot list net of the bits-back it carries, per copy
V = prep["meta"]["variants"]


def dS(dC, dce, s):
    return 2 * dC + s * dce * N8


print("eval: %d scored tokens, %d batches, base %.5f bits/token" % (ev["scored"], ev["batches"], ev["base_bits"]))
print()
print("| variant | stored weights | rel. output error | NP2 B (full) | ΔC per copy | gates-only ΔC | ΔCE bits/token (se) |"
      " ΔS s 0.734 | ΔS s 0.5 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
for v, i in V.items():
    if i.get("kind") != "requant" and v != "base":
        continue
    b = by.get(v)
    pc = 0 if i.get("gauge") in (None, "ctl") else PIV
    dC = None if b is None else b - B0 + pc
    d = ev["delta"].get(v)
    dce = 0.0 if v == "base" else (d["vs_base"] if d else None)
    se = 0.0 if v == "base" else (d["se"] if d else None)
    go = dg.get(v, {}).get("gates_only")
    print("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        v, i.get("stored", 589824), "%.4f" % i["out_err"] if "out_err" in i else "0",
        "{:,}".format(b) if b else "–", "%+.1f KB" % (dC / 1e3) if dC is not None else "–",
        "%+.1f KB" % ((go - G0 + pc) / 1e3) if go and G0 else "–",
        "%+.5f (%.5f)" % (dce, se) if dce is not None else "–",
        "%+.0f KB" % (dS(dC, dce, 0.734) / 1e3) if dC is not None and dce is not None else "–",
        "%+.0f KB" % (dS(dC, dce, 0.5) / 1e3) if dC is not None and dce is not None else "–"))
print()
print("| float variant | rel. output error | ΔCE vs base (se) | ΔCE vs noact (se) |")
print("|---|---:|---:|---:|")
for v, i in V.items():
    if i.get("kind") in ("requant",) or v == "base" or i.get("check"):
        continue
    d = ev["delta"].get(v)
    if not d:
        continue
    print("| %s | %s | %+.5f (%.5f) | %s |" % (
        v, "%.4f" % i["out_err"] if "out_err" in i else ("%.1e" % i["float_err"] if "float_err" in i else "–"),
        d["vs_base"], d["se"], "%+.5f (%.5f)" % (d["vs_noact"], d["se_noact"]) if "vs_noact" in d else "–"))
print()
print("ctl coder split (full container; codes only / scales only):")
for v, r in sorted(dg.items()):
    if "full_codes" in r:
        print("  %-10s codes only %+8d  scales only %+6d  gates-only stream %+8d" % (
            v, r["full_codes"] - B0, r["full_scales"] - B0, r["gates_only"] - G0))
