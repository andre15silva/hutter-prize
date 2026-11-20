"""Slot 21: per-page value of a component from two L1_DUMP runs on the identical stream (control vs ablation).
Gating curve: switch the component off on the pages with the lowest value per stream byte (time ~ bytes)."""
import sys, numpy as np
SEP = b'  L/\xdf\x98N\n'
dt = np.dtype([('pos','<u4'),('c','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
LO = 18_930_000
ctl = np.fromfile(sys.argv[1], dtype=dt); var = np.fromfile(sys.argv[2], dtype=dt)
n = min(len(ctl), len(var)); ctl = ctl[:n]; var = var[:n]
assert (ctl['c'] == var['c']).all()
b = ctl['c'].tobytes()
coded = (ctl['fl'] & 2) > 0
cc = np.concatenate([[0.], np.cumsum(ctl['fin'].astype(np.float64))])
cv = np.concatenate([[0.], np.cumsum(var['fin'].astype(np.float64))])
cn = np.concatenate([[0], np.cumsum(coded.astype(np.int64))])
starts = []
i = b.find(SEP, LO)
while i >= 0:
    starts.append(i + len(SEP)); i = b.find(SEP, i + len(SEP))
P = []
for s, e in zip(starts[:-1], starts[1:]):
    P.append((s, e - s, cn[e] - cn[s], cc[e] - cc[s], cv[e] - cv[s]))
P = np.array(P)
s, L, nc, fc, fv = P.T
val = fv - fc
print(f'pages {len(P)}, stream bytes {L.sum():,.0f}, coded bytes {nc.sum():,.0f}, ctl {fc.sum()/8:,.0f} B, '
      f'value {val.sum()/8:,.0f} B ({val.sum()/fc.sum():.3%})')
for wname, w in (('stream bytes', L), ('coded bytes', nc)):
    dens = val / np.maximum(w, 1)
    o = np.argsort(dens)
    cw = np.cumsum(w[o]) / w.sum(); cvl = np.cumsum(val[o]) / val.sum()
    row = []
    for f in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        k = np.searchsorted(cw, f); row.append(f'{f:.1f}:{cvl[k]:.3f}')
    print(f'time ~ {wname}: off-fraction -> value lost  ' + ' '.join(row))
    q = np.percentile(dens[w > 0], [5, 10, 25, 50, 75, 90, 95])
    print('   value per byte (bits) pct 5/10/25/50/75/90/95:', ' '.join(f'{x:.4f}' for x in q))
    print('   negative-value pages: %d (%.1f%% of bytes), their value %.0f B' % ((val < 0).sum(), 100*w[val < 0].sum()/w.sum(), val[val < 0].sum()/8))
# size classes
for lo, hi in ((0, 500), (500, 2000), (2000, 8000), (8000, 32000), (32000, 1e9)):
    m = (L >= lo) & (L < hi)
    print(f'pages {lo:>6}-{hi:<10.0f} n={m.sum():6d} bytes {L[m].sum()/L.sum():6.1%} value share {val[m].sum()/val.sum():6.1%} '
          f'rel value {val[m].sum()/fc[m].sum():.3%}')
np.save(sys.argv[3], P)
