#!/usr/bin/env python3
"""occ_summary.py <name>=<occupancy.tsv> ...: weight-count-weighted code occupancy (share of |code| = 0..qmax) over all
quantised tensors, plus the odd-level share |q| in {1,3} (the size term's workaround in upstream's QAT; slot 04)."""
import csv
import sys

print("arm\tn_codes\t" + "\t".join("|q|=%d" % k for k in range(8)) + "\t|q|in{1,3}\t|q|in{1,3}/|q|in{1..4}")
for a in sys.argv[1:]:
    name, path = a.split("=", 1)
    tot = [0.0] * 8
    n = 0
    for r in csv.DictReader(open(path), delimiter="\t"):
        w = int(r["rows"]) * int(r["cols"])
        n += w
        for k in range(8):
            tot[k] += w * float(r.get("share_0" if k == 0 else "share_pm%d" % k, 0) or 0)
    s = [t / n for t in tot]
    odd = s[1] + s[3]
    print("%s\t%d\t%s\t%.4f\t%.3f" % (name, n, "\t".join("%.4f" % x for x in s), odd, odd / max(s[1] + s[2] + s[3] + s[4], 1e-12)))
