#!/usr/bin/env python3
"""front98.py <main dir> <front dir>: one table of the requantised families (bytes per copy incl. pivot lists, CE)
from both runs of stats98/bytes98 (main: c 1-2, front: c 1.6-4); main wins where both have a value"""
import json, os, sys
N8 = 487298491 / 8
PIV = 24 * 172.277 / 8
rows = {}
for d in sys.argv[1:][::-1]:
    prep = json.load(open(os.path.join(d, "prep.json")))["meta"]["variants"]
    ev = json.load(open(os.path.join(d, "eval.json")))
    by = {json.loads(l)["variant"]: json.loads(l)["bytes"] for l in open(os.path.join(d, "bytes.jsonl"))}
    for v, i in prep.items():
        if i.get("kind") != "requant":
            continue
        r = rows.setdefault(v, {"gauge": i["gauge"], "c": i["c"]})
        r["err"] = i["out_err"]
        if v in by:
            r["dC"] = by[v] - 3469278 + (0 if i["gauge"] == "ctl" else PIV)
        if v in ev["delta"]:
            r["ce"], r["se"] = ev["delta"][v]["vs_base"], ev["delta"][v]["se"]
        if i["gauge"] == "ctl" and i["c"] == 1.0:
            r["ce"], r["se"] = 0.0, 0.0
print("| family | c | rel. output error | ΔC per copy | ΔCE bits/token (se) | ΔS s 0.734 | ΔS s 0.5 |")
print("|---|---:|---:|---:|---:|---:|---:|")
for g in ("ctl", "upiv", "dpiv", "orth", "orthw"):
    for v, r in sorted(((v, r) for v, r in rows.items() if r["gauge"] == g), key=lambda x: x[1]["c"]):
        if "dC" not in r and "ce" not in r:
            continue
        dC, ce = r.get("dC"), r.get("ce")
        f = lambda s: "%+.0f KB" % ((2 * dC + s * ce * N8) / 1e3) if dC is not None and ce is not None else "–"
        print("| %s | %g | %.3f | %s | %s | %s | %s |" % (
            g, r["c"], r["err"], "%+.1f KB" % (dC / 1e3) if dC is not None else "–",
            "%+.4f (%.4f)" % (ce, r["se"]) if ce is not None else "–", f(0.734), f(0.5)))
