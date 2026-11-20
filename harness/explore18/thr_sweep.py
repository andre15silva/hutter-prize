#!/usr/bin/env python3
"""Slot 18: flagged-row loss floor vs threshold from a base dump (row_skip mode 0). For each rule, bits per flagged row
of the static mix {tf, prior, match} vs {prior, match} (fitted per match-class bucket, in-sample), and the share of
scored rows flagged.  thr_sweep.py d_base.bin"""
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from skip_mix import DT, mixbits
a = np.fromfile(sys.argv[1], dtype=DT)
n = len(a)
rules = [("pq>=%d" % q, a["pq"] >= q) for q in (240, 245, 250, 252, 253, 254)]
rules += [("mc>=%d" % m, a["mc"] >= m) for m in (12, 15)]
rules += [("pq>=252&mc>=15", (a["pq"] >= 252) & (a["mc"] >= 15)), ("pq>=245&mc>=8", (a["pq"] >= 245) & (a["mc"] >= 8))]
for lab, f in rules:
    k = int(f.sum())
    if k == 0:
        continue
    b1 = mixbits(a["ptf"][f], a["ppr"][f], a["hit"][f], a["mc"][f], True)
    b0 = mixbits(a["ptf"][f], a["ppr"][f], a["hit"][f], a["mc"][f], False)
    print("%-16s share %.4f  with-tf %.4f  without %.4f  loss/flagged-row %.4f  (break-even 0.033-0.058)" % (lab, k / n, b1 / k, b0 / k, (b0 - b1) / k))
