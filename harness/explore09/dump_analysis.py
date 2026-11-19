"""Slot 09: where does the transformer's loss fall relative to what the other experts already predict?

Input: l1_dump.bin of a -DL1_DUMP=1 run (24-byte records, see compressor/src/l1_dump.h).
All numbers in bits; one stream byte = one transformer token.
"""
import sys
import numpy as np

dt = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
d = np.fromfile(sys.argv[1], dtype=dt)
lo = int(sys.argv[2]) if len(sys.argv) > 2 else 18_930_000   # first article byte (stream_layout: 18.93 MB)
print(f'records {len(d):,}, pos {d["pos"][0]}..{d["pos"][-1]}, contiguous {bool((np.diff(d["pos"].astype(np.int64)) == 1).all())}')
print(f'whole prefix: final {d["fin"].sum()/8:,.0f} B')
a = d[(d['pos'] >= lo) & ((d['fl'] & 1) == 1)]          # article zone, transformer live
z = d[(d['pos'] >= lo)]
print(f'article zone from {lo:,}: {len(z):,} bytes, transformer live on {len(a):,} ({len(a)/len(z):.1%})')
N = len(a)
fin, tf, fx, pp = (a[k].astype(np.float64) for k in ('fin', 'tf', 'fx', 'pp'))
print(f'mean bits/token  final {fin.mean():.4f}  tf {tf.mean():.4f}  fxcm {fx.mean():.4f}  ppmd {pp.mean():.4f}')
print(f'min(tf,fx,pp) per byte (oracle switch) {np.minimum(tf, np.minimum(fx, pp)).mean():.4f}')
oth = np.minimum(fx, pp)                       # the better of the two CPU experts on this byte
match_ok = (a['mb'] == a['c']) & (a['ml'] > 0)
T = tf.sum()


def row(name, m):
    n = m.sum()
    if n == 0:
        return
    print(f'{name:38s} rows {n/N:6.1%}  tf-loss share {tf[m].sum()/T:6.1%}  tf {tf[m].mean():.3f}  '
          f'fx {fx[m].mean():.3f}  pp {pp[m].mean():.3f}  final {fin[m].mean():.3f}  '
          f'tf-loss/all-tokens {tf[m].sum()/N:.4f} b/tok')


print('\n-- rows by confidence of the CPU experts (p of the true byte = 2^-cost)')
for thr_p in (0.99, 0.9, 0.7, 0.5):
    c = -np.log2(thr_p)
    row(f'max(p_fx,p_pp) > {thr_p}', oth < c)
row('max(p_fx,p_pp) <= 0.5', oth >= 1.0)
print('\n-- rows by the match channel (predicted byte == true byte), length field')
for l0, l1 in ((1, 8), (8, 16), (16, 32), (32, 256)):
    row(f'match right, len in [{l0},{l1})', match_ok & (a['ml'] >= l0) & (a['ml'] < l1))
row('match wrong (len>0)', (~match_ok) & (a['ml'] > 0))
row('no match', a['ml'] == 0)
print('\n-- rows by the transformer\'s own confidence')
for lo_c, hi_c in ((0, 0.152), (0.152, 1), (1, 4), (4, 99)):
    row(f'tf cost in [{lo_c},{hi_c})', (tf >= lo_c) & (tf < hi_c))
print('\n-- where tf is worse than the better CPU expert')
row('tf > oth (CPU expert better)', tf > oth)
row('tf > oth + 1 bit', tf > oth + 1)
print(f'\nexcess of tf over oth where oth is better: {np.maximum(tf - oth, 0).sum()/N:.4f} b/tok; '
      f'excess of oth over tf: {np.maximum(oth - tf, 0).sum()/N:.4f} b/tok')
# per-row redundancy: on rows where the CPU experts are confident, the transformer's contribution to the mix is small
c9 = oth < -np.log2(0.9)
print(f'\nrows with CPU p>0.9: final {fin[c9].sum()/8/1e3:,.1f} KB, tf-alone {tf[c9].sum()/8/1e3:,.1f} KB, '
      f'oth {oth[c9].sum()/8/1e3:,.1f} KB; other rows: final {fin[~c9].sum()/8/1e3:,.1f} KB, tf {tf[~c9].sum()/8/1e3:,.1f} KB, '
      f'oth {oth[~c9].sum()/8/1e3:,.1f} KB')

# training-effort proxy: the L1 norm of the CE gradient w.r.t. the logits of a row is 2 * (1 - p_true)
g = 1.0 - np.exp2(-tf)
for thr_p in (0.99, 0.9, 0.7, 0.5):
    m = oth < -np.log2(thr_p)
    print(f'gradient share of rows with max(p_fx,p_pp) > {thr_p}: {g[m].sum()/g.sum():.1%}  (loss share {tf[m].sum()/T:.1%})')
m = match_ok & (a['ml'] >= 32)
print(f'gradient share of rows with match right, len >= 32: {g[m].sum()/g.sum():.1%}')
print(f'conversion: 0.01 b/tok = 0.57 MB of S; tf loss on rows with CPU p > 0.9 = {tf[c9].sum()/N:.4f} b/tok '
      f'= {tf[c9].sum()/N/0.01*0.57:.2f} MB if it were all recoverable elsewhere (loose bound)')
