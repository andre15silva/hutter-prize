#!/usr/bin/env python3
"""Row statistics of the candidate weight sets (for the evaluator's per-row quantiser ranges).

  python -I q3_rowstats.py <upstream 2.0 root> <MANIFEST.tsv> <out.tsv>
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import np2lib

up, man, out = sys.argv[1:4]
npc, wc = np2lib.load_upstream(up)
lines = [l.rstrip("\n").split("\t") for l in open(man)]
hdr, rows = lines[0], lines[1:]
with open(out, "w") as f:
    f.write("id\trows\trows_all_zero\trows_all_zero_scale_nonzero\trows_max1\trows_max2_3\trows_max4_7\tint4_tensors\n")
    for r in rows:
        d = dict(zip(hdr, r))
        es = np2lib.read_raw(npc, d["raw"])
        ix = np2lib.index(es)
        z = zs = m1 = m3 = m7 = n = nt = 0
        for e in es:
            if not e.name.endswith(".weight.q"):
                continue
            mx = np.abs(e.m2()).max(axis=1)
            sc = es[ix[e.name[:-2] + ".scale"]].a.reshape(-1)
            n += mx.size; nt += 1
            z += int((mx == 0).sum()); zs += int(((mx == 0) & (sc != 0)).sum())
            m1 += int((mx == 1).sum()); m3 += int(((mx > 1) & (mx <= 3)).sum()); m7 += int((mx > 3).sum())
        f.write("%s\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n" % (d["id"], n, z, zs, m1, m3, m7, nt))
