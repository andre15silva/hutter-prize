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
i0 = next(j for j in range(min(len(pc), len(pv))) if pc[j][1] != pv[j][1])
s0 = pc[i0][0]; assert pv[i0][0] == s0
# realign: first page index after the region where both page sequences agree at equal offsets from then on
offc = {h: (j, s) for j, (s, h) in enumerate(pc)}
i1 = None
for j in range(len(pv) - 1, i0, -1):
    s, h = pv[j]
    if h not in offc or offc[h][1] != s:
        i1 = j + 1; break
s1 = pv[i1][0]; assert pc[i1][0] == s1, (pc[i1][0], s1)
setc = sorted(h for _, h in pc[i0:i1]); setv = sorted(h for _, h in pv[i0:i1])
print(f'region pages {i0}..{i1} ({i1 - i0} pages), offsets [{s0:,}, {s1:,}) = {s1 - s0:,} stream bytes; '
      f'same multiset of pages: {setc == setv}')
print(f'bytes identical before s0: {bc[:s0] == bv[:s0]}; after s1 (to {n:,}): {bc[s1:n] == bv[s1:n]}')
for name, a, b_ in (('prefix [0,s0)', 0, s0), ('REGION [s0,s1)', s0, s1), ('tail [s1,end)', s1, n)):
    print(f'-- {name}: {b_ - a:,} bytes')
    for k in K:
        x = (cc[k][b_] - cc[k][a]) / 8; y = (cv[k][b_] - cv[k][a]) / 8
        print(f'   {k:4s} control {x:14,.0f} B  variant {y:14,.0f} B  delta {y - x:+10,.0f} B ({(y - x) / x:+.3%})')
