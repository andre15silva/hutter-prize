#!/usr/bin/env python3
"""stoptable.py TRAIN.dr EVAL.dr...: a learned stopping signal for speculative batching (slot 08 family 1, variation).
P(draft correct | PPMd-confidence bucket, match class or none, match==PPMd argmax) is counted on TRAIN; the draft is
the match byte when its estimated probability beats PPMd's, else the PPMd argmax; a pass extends while the table
probability of the next draft >= tau (cap M). Cost per pass = measured C(m) of the EPYC 9534 (+5 % per wasted row)."""
import sys
import numpy as np
C = np.array([0, 1, 1.669, 2.413, 3.134, 3.892, 4.648, 5.39, 6.141, 6.88, 7.62, 8.36, 9.109, 9.86, 10.6, 11.35, 12.086])
REC = np.dtype([("conf", "<f4"), ("parg", "u1"), ("tgt", "u1"), ("mb", "u1"), ("mc", "u1")])


def load(p):
    r = np.fromfile(p, REC)
    contig = (r["mc"] >> 7) & 1
    mc = r["mc"] & 15
    hasm = r["mb"] != 208
    agree = hasm & (r["mb"] == r["parg"])
    cb = np.clip((np.maximum(r["conf"], 0) * 20).astype(int), 0, 19)
    mcls = np.where(hasm, mc, 16)
    key = (cb * 17 + mcls) * 2 + agree
    okp = (r["parg"] == r["tgt"]) & (contig == 1)
    okm = hasm & (r["mb"] == r["tgt"]) & (contig == 1)
    return key, okp, okm, hasm


def table(key, ok):
    n = np.bincount(key, minlength=680); k = np.bincount(key, weights=ok, minlength=680)
    return (k + 1) / (n + 2)


def sim(p, ok, M, tau, eps=0.05):
    n = len(p); t = 0; cost = 0.0; passes = 0
    while t < n:
        m = 1
        while m < M and t + m - 1 < n - 1 and p[t + m - 1] >= tau:
            m += 1
        a = 1
        while a < m and ok[t + a - 1]:
            a += 1
        cost += C[m] + eps * (m - a); passes += 1; t += a
    return cost / n


key, okp, okm, hasm = load(sys.argv[1])
tp, tm = table(key, okp), table(key, okm)
for f in sys.argv[2:]:
    key, okp, okm, hasm = load(f)
    pp, pm = tp[key], np.where(hasm, tm[key], 0)
    usem = pm > pp
    p = np.maximum(pp, pm)
    ok = np.where(usem, okm, okp)
    best = min((sim(p, ok, M, tau), M, tau) for M in (4, 8, 16) for tau in (0.6, 0.7, 0.8, 0.85, 0.9, 0.95))
    print("%s: learned-table policy rel_time %.4f (M=%d tau=%.2f)" % (f, *best))
