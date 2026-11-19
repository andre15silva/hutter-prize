#!/usr/bin/env python3
"""Fit per-class (T, a) on one grid file, evaluate on others. python3 calib_fit.py fit.bin eval1.bin [eval2.bin ...]
Also reports the oracle (fit on the eval file itself) and a global single (T, a)."""
import sys, numpy as np
def load(p):
    b = open(p, 'rb').read()
    NC, NT, NA, _ = np.frombuffer(b[:16], np.int32)
    cnt = np.frombuffer(b[16:16 + 8 * NC], np.int64)
    acc = np.frombuffer(b[16 + 8 * NC:], np.float64).reshape(NC, NT, NA)
    return cnt, acc
T = [0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.96, 1.00, 1.04, 1.08, 1.12, 1.18, 1.25, 1.35, 1.50]
A = [-0.15, -0.10, -0.05, 0.00, 0.05, 0.10, 0.20]
i0, j0 = T.index(1.00), A.index(0.00)
cf, af = load(sys.argv[1])
g = af.sum(0); gi, gj = np.unravel_index(g.argmin(), g.shape)
for mincount in (200, 1000):
    best = af.reshape(len(cf), -1).argmin(1)
    best[cf < mincount] = i0 * len(A) + j0
    for p in sys.argv[2:]:
        ce, ae = load(p)
        n = ce.sum(); base = ae[:, i0, j0].sum()
        flat = ae.reshape(len(ce), -1)
        tab = flat[np.arange(len(ce)), best].sum()
        glob = ae[:, gi, gj].sum()
        orac = flat.min(1).sum()
        print('%s fit-min-count %d: rows %d base %.6f b/tok | per-class table %+.6f | global (T=%.2f,a=%.2f) %+.6f | oracle on itself %+.6f'
              % (p, mincount, n, base / n, (tab - base) / n, T[gi], A[gj], (glob - base) / n, (orac - base) / n))
print('classes with >=200 fit rows:', int((cf >= 200).sum()))
