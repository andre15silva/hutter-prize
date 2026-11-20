#!/usr/bin/env python3
"""ftrec_report.py <runs/e12/ftrec>: table of the slot-12 compressor-side fine-tune arms.
For each arm and checkpoint: C40 strict bits/token, dCE vs shipped (1.279962 on C40), fraction of the start damage
recovered, and the ship-once verdict: comp9 saves |dC0| once (dC0 = start container - shipped), archive9 carries W'
(bytes NOT measured here: export separately), so the CE condition alone is dCE < |dC0| / 56.65 MB per bit/token."""
import glob
import json
import os
import sys

R = sys.argv[1]
SHIP = 1.279962
DC0 = {"ship": 0, "c07": -617036, "c05": -102717}
print("arm\tckpt\tbits_c40\tdCE_vs_ship\trecovered\tbreak_even_dCE\tpays_on_CE")
for a in sorted(glob.glob(os.path.join(R, "arms", "*"))):
    arm = os.path.basename(a)
    dc0 = DC0.get(arm.split("-")[0], 0)
    be = abs(dc0) / 56.65e6
    pts = {}
    for e in sorted(glob.glob(os.path.join(a, "eval-s*", "result.json"))):
        ck = os.path.basename(os.path.dirname(e))[6:]
        pts[int(ck)] = json.load(open(e))["evals"][-1]["bits_per_tok"]
    if not pts:
        continue
    b0 = pts.get(0)
    for ck in sorted(pts):
        d = pts[ck] - SHIP
        rec = (b0 - pts[ck]) / (b0 - SHIP) if b0 is not None and b0 - SHIP > 1e-6 else float("nan")
        print("%s\t%d\t%.6f\t%+.6f\t%.3f\t%.6f\t%s" % (arm, ck, pts[ck], d, rec, be, "yes" if dc0 and d < be else "no"))
