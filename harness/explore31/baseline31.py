"""baseline31.py <cost.npz>: what the container coder spends, by symbol and by tensor family"""
import re
import sys
from collections import defaultdict

import numpy as np

z = np.load(sys.argv[1])
names = [k[2:] for k in z.files if k.startswith("q/")]
Q = np.concatenate([z["q/" + n].reshape(-1) for n in names]).astype(np.int64)
C = np.concatenate([z["c/" + n].reshape(-1) for n in names]).astype(np.float64)
ok = np.isfinite(C)
zr = sum(z["zr/" + n].sum() for n in names)
print("weights %d, coded (non-zero rows) %d, symbol bits %.0f B, zero-row flags %.0f B" % (Q.size, ok.sum(), C[ok].sum() / 8, zr / 8))
print("q    share%%    bits/sym   share of bytes")
tot = C[ok].sum()
for v in range(-7, 8):
    m = ok & (Q == v)
    print("%+d  %7.3f  %8.3f  %7.3f" % (v, 100 * m.sum() / ok.sum(), C[m].mean() if m.any() else 0, 100 * C[m].sum() / tot))
fam = defaultdict(lambda: [0, 0.0])
for n in names:
    f = re.sub(r"blocks\.\d+\.", "", n)
    f = re.sub(r"\.weight\.q$|\.q$", "", f)
    c = z["c/" + n]
    fam[f][0] += c.size
    fam[f][1] += np.nansum(c)
print("\nfamily                                   weights     bytes   bits/w")
for f, (n, b) in sorted(fam.items(), key=lambda x: -x[1][1]):
    print("%-40s %9d %9.0f %7.3f" % (f, n, b / 8, b / n))
# parity view: how many bits does a 'LSB' of |q| carry under an ideal order-0 split?
a = np.abs(Q[ok])
for name, pairs in [("{0,1}{2,3}{4,5}{6,7}", [(0, 1), (2, 3), (4, 5), (6, 7)]), ("{1,2}{3,4}{5,6}", [(1, 2), (3, 4), (5, 6)]),
                    ("{0,2}{4,7}", [(0, 2), (4, 7)]), ("{2,3}{4,5}{6,7}", [(2, 3), (4, 5), (6, 7)])]:
    bits = 0.0
    nn = 0
    for lo, hi in pairs:
        n0, n1 = (a == lo).sum(), (a == hi).sum()
        n = n0 + n1
        if n0 and n1:
            p = n0 / n
            bits += n * (-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))
        nn += n
    print("order-0 entropy of the choice within pairs %s: %.0f B over %d weights (%.3f bits each)" % (name, bits / 8, nn, bits / max(nn, 1)))
