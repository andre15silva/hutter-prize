"""Slot 19: exact cost of a reordered region in two L1 dumps (control vs variant).

The variant permutes a contiguous run of pages; before and after that run both streams are byte-identical at equal
offsets.  The region [s0, s1) is found from the page-hash sequences, checked to hold the same multiset of pages, and
its exact cost (final, transformer alone, fxcm, PPMd) is summed in both runs.  Also reports the cost of the identical
prefix [0, s0) and of the identical tail [s1, end) to show the effect is confined to the region.
usage: region_cost.py CONTROL_DUMP VARIANT_DUMP
"""
import sys, hashlib
import numpy as np
SEP = b'  L/\xdf\x98N\n'
dt = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
K = ('fin', 'tf', 'fx', 'pp')


def load(path):
    d = np.memmap(path, dtype=dt, mode='r')
    b = np.ascontiguousarray(d['c']).tobytes()
    cum = {k: np.concatenate([[0.0], np.cumsum(np.asarray(d[k], dtype=np.float64))]) for k in K}
    st = []; i = b.find(SEP)
    while i >= 0:
        st.append(i + len(SEP)); i = b.find(SEP, i + 1)
    pages = [(st[j], hashlib.blake2b(b[st[j]:st[j + 1]], digest_size=12).digest()) for j in range(len(st) - 1)]
    return b, cum, pages


bc, cc, pc = load(sys.argv[1]); bv, cv, pv = load(sys.argv[2])
n = min(len(bc), len(bv))
print(f'dumped bytes: control {len(bc):,} variant {len(bv):,}')
# The metadata block is written in stream order, so its length (and every later offset) can differ between orders;
# pages are therefore matched by content hash and position in the page sequence, not by offset.
m = min(len(pc), len(pv)) - 1          # ignore the last complete page (the stop may cut differently)
i0 = next(j for j in range(m) if pc[j][1] != pv[j][1])
i1 = next(j + 1 for j in range(m - 1, i0, -1) if pc[j][1] != pv[j][1])
same_before = all(pc[j][1] == pv[j][1] for j in range(i0))
setc = sorted(h for _, h in pc[i0:i1]); setv = sorted(h for _, h in pv[i0:i1])
print(f'meta/prefix bytes before the first page: control {pc[0][0]:,} variant {pv[0][0]:,}')
print(f'region pages [{i0}, {i1}) = {i1 - i0} pages; control offsets [{pc[i0][0]:,}, {pc[i1][0]:,}), variant '
      f'[{pv[i0][0]:,}, {pv[i1][0]:,}); same multiset {setc == setv}; identical page sequence before: {same_before}')
spans = (('before first page', (0, pc[0][0]), (0, pv[0][0])),
         ('pages before region', (pc[0][0], pc[i0][0]), (pv[0][0], pv[i0][0])),
         ('REGION', (pc[i0][0], pc[i1][0]), (pv[i0][0], pv[i1][0])),
         ('pages after region', (pc[i1][0], pc[m][0]), (pv[i1][0], pv[m][0])))
for name, (a0, a1), (b0, b1) in spans:
    print(f'-- {name}: control {a1 - a0:,} bytes, variant {b1 - b0:,} bytes')
    for k in K:
        x = (cc[k][a1] - cc[k][a0]) / 8; y = (cv[k][b1] - cv[k][b0]) / 8
        print(f'   {k:4s} control {x:14,.0f} B  variant {y:14,.0f} B  delta {y - x:+10,.0f} B ({(y - x) / max(x, 1):+.3%})')
# within the region: cost by chunk-relative position is not recoverable here; give the per-page delta spread
cpage = {h: (cc['fin'][pc[j + 1][0]] - cc['fin'][pc[j][0]]) for j, (_, h) in enumerate(pc[i0:i1], start=i0)}
vpage = {h: (cv['fin'][pv[j + 1][0]] - cv['fin'][pv[j][0]]) for j, (_, h) in enumerate(pv[i0:i1], start=i0)}
d = np.array([vpage[h] - cpage[h] for h in cpage if h in vpage]) / 8
print(f'region per-page final delta: sum {d.sum():+,.0f} B, s.e. of sum (page-level) {d.std(ddof=1) * np.sqrt(d.size):,.0f} B')
