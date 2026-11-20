"""Slot 21: per-page features from the control dump (comp9-side, no counterfactual) + 2-fold predicted fxcm value
density, saved aligned with pages_fxn2.npy."""
import sys, numpy as np
SEP = b'  L/\xdf\x98N\n'
dt = np.dtype([('pos','<u4'),('c','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
LO = 18_930_000
ctl = np.fromfile(sys.argv[1], dtype=dt)
P = np.load(sys.argv[2]); s = P[:, 0].astype(np.int64); L = P[:, 1].astype(np.int64); val = P[:, 4] - P[:, 3]
cum = lambda x: np.concatenate([[0.], np.cumsum(x.astype(np.float64))])
C = {k: cum(ctl[k]) for k in ('fin', 'tf', 'fx', 'pp')}
e = s + L
F = {k: (C[k][e] - C[k][s]) / L for k in C}
c = ctl['c']
def frac(mask):
    m = cum(mask); return (m[e] - m[s]) / L
fr = {'hi': frac(c >= 128), 'digit': frac((c >= 48) & (c < 58)), 'brack': frac((c == 91) | (c == 93) | (c == 123) | (c == 125) | (c == 124)),
      'nl': frac(c == 10), 'ml': frac(ctl['ml'] >= 16)}
X = np.column_stack([np.ones(len(L)), F['fin'], F['tf'], F['fx'], F['pp'], F['fx'] - F['tf'], (F['fx'] - F['tf'])**2, F['tf'] - F['fin'],
                     np.log(L), fr['hi'], fr['digit'], fr['brack'], fr['nl'], fr['ml']])
y = val / L; pred = np.zeros_like(y); predN = np.zeros_like(y)
XN = np.delete(X, [3, 5, 6], axis=1)   # without fxcm's own cost (comp9 would not need a shadow fxcm)
for par in (0, 1):
    tr = (np.arange(len(y)) % 2) != par; te = ~tr
    w = np.sqrt(L[tr])[:, None]
    pred[te] = X[te] @ np.linalg.lstsq(X[tr] * w, y[tr] * w[:, 0], rcond=None)[0]
    predN[te] = XN[te] @ np.linalg.lstsq(XN[tr] * w, y[tr] * w[:, 0], rcond=None)[0]
print('corr full %.3f, no-fx %.3f' % (np.corrcoef(pred, y)[0, 1], np.corrcoef(predN, y)[0, 1]))
np.save(sys.argv[3], pred); np.save(sys.argv[4], predN)
