#!/usr/bin/env python3
"""Slot 25 proxy table: python3 analyse.py <dir of result json files>  (newest file per tag wins)"""
import glob, json, os, sys

d = sys.argv[1]
res = {}
for p in sorted(glob.glob(os.path.join(d, "*.json")), key=os.path.getmtime):
    tag = os.path.basename(p).rsplit("_", 1)[0]
    try:
        res[tag] = json.load(open(p))
    except ValueError:
        pass


def row(tag, ref):
    r = res[tag]
    b = r["bpc_train"]
    out = "%-8s %-46s %9d %8.0fk %8.4f %8.4f" % (tag, (r.get("ops") or "-")[:46], r["params"], r["macs_per_token"] / 1e3,
                                                 b, r["bpc_heldout"])
    if ref in res and tag != ref:
        rr = res[ref]
        dm = r["macs_per_token"] / rr["macs_per_token"] - 1
        db = b - rr["bpc_train"]
        out += " %+8.4f %+7.2f%% %+6.1f%%" % (db, 100 * db / rr["bpc_train"], 100 * dm)
        if "preserve_exact" in r:
            out += "  exact=%s ins=%.4f" % (r["preserve_exact"], r["bpc_train_at_insert"])
        g = r.get("gates_final") or []
        if g:
            out += "  g=[" + " ".join("%.2f" % x for x in g) + "]"
    return out


print("%-8s %-46s %9s %9s %8s %8s %8s %8s %7s" % ("tag", "ops", "params", "MAC/tok", "in-samp", "heldout", "d in", "d rel",
                                                  "d MAC"))
print("-- fine-tunes from the 8-layer base (2 epochs, rewarm); d vs ctl")
for t in ["ctl", "ctl_s1", "L01", "L23", "L23_s1", "L45", "L67", "MLP4", "MIX4", "U23", "L23g1", "L23gs1", "L2345"]:
    if t in res:
        print(row(t, "ctl" if not t.endswith("_s1") else "ctl_s1"))
print("-- from scratch (6 epochs); d vs S8")
for t in ["S8", "S8L23", "S10"]:
    if t in res:
        print(row(t, "S8"))
if all(k in res for k in ("S8", "S8L23", "S10")):
    s8, sl, s10 = (res[k]["bpc_train"] for k in ("S8", "S8L23", "S10"))
    print("scratch: loop/unique gain ratio (S8L23 vs S10, same compute) = %.3f" % ((s8 - sl) / (s8 - s10)))
if all(k in res for k in ("ctl", "L23", "U23")):
    c, l, u = (res[k]["bpc_train"] for k in ("ctl", "L23", "U23"))
    print("retrofit: loop/unique gain ratio (L23 vs U23) = %.3f" % ((c - l) / (c - u)))
if all(k in res for k in ("ctl", "L23", "S8", "S8L23")):
    print("retrofit capture: (ctl-L23)/(S8-S8L23) = %.3f" % ((res["ctl"]["bpc_train"] - res["L23"]["bpc_train"]) /
                                                              (res["S8"]["bpc_train"] - res["S8L23"]["bpc_train"])))
