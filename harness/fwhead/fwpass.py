#!/usr/bin/env python3
"""fwpass.py <arm train dir> [...]: per in-order pass over the slice, the training-time sums of fw.r0.jsonl in
bits/token: CE main, CE fw (head alone), CE of the fixed mixture 0.6 p_main + 0.4 p_fw. A pass = per_epoch micro-batches
(read from the run's FW47 line count: the number of records with mb <= k * per). Values are measured on each
micro-batch BEFORE the optimizer step that uses it (prequential within a pass)."""
import json
import math
import sys

PER = int(sys.argv[1]) if sys.argv[1].isdigit() else 184
dirs = sys.argv[2:] if sys.argv[1].isdigit() else sys.argv[1:]
for d in dirs:
    recs = [json.loads(l) for l in open(d + "/fw.r0.jsonl")]
    print("==", d)
    for p in range(0, (len(recs) + PER - 1) // PER):
        rs = recs[p * PER:(p + 1) * PER]
        n = sum(r["rows"] for r in rs)
        f = lambda k: sum(r[k] for r in rs) / n / math.log(2)
        print("pass %d (%3d mbs, %d rows): main %.6f fw %.6f mix %.6f  value %.6f" % (
            p + 1, len(rs), n, f("main"), f("fw"), f("mix"), f("main") - f("mix")))
