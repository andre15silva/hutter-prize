"""Slot 09, F6 (article order): per-page cost comparison of two L1_DUMP runs with different article orders.

Pages are the stream segments between page separators; a page is identified by the hash of its bytes, so the
same page can be found at different stream positions. Only complete pages that lie in the article zone
(start >= LO) of both runs and occur exactly once in each are compared.
usage: compare_pages.py CONTROL_DUMP VARIANT_DUMP [LO]
"""
import sys, hashlib
import numpy as np

SEP = b'  L/\xdf\x98N\n'
dt = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
LO = int(sys.argv[3]) if len(sys.argv) > 3 else 18_930_000


def pages(path):
    n = (np.fromfile(path, dtype='u1').size // 24) if False else None
    d = np.fromfile(path, dtype=dt)
    b = d['c'].tobytes()
    cum = {k: np.concatenate([[0.0], np.cumsum(d[k].astype(np.float64))]) for k in ('fin', 'tf', 'fx', 'pp')}
    out = {}; dup = set()
    i = b.find(SEP, LO)
    while i >= 0:
        s = i + len(SEP)
        j = b.find(SEP, s)
        if j < 0:
            break                     # last page may be incomplete
        e = j + len(SEP)
        h = hashlib.blake2b(b[s:e], digest_size=12).digest()
        if h in out:
            dup.add(h)
        out[h] = (s, e - s) + tuple(cum[k][e] - cum[k][s] for k in ('fin', 'tf', 'fx', 'pp'))
        i = j
    for h in dup:
        out.pop(h, None)
    return out, len(d)


a, na = pages(sys.argv[1]); v, nv = pages(sys.argv[2])
common = [h for h in a if h in v]
print(f'control: {len(a)} pages ({na:,} bytes dumped); variant: {len(v)} pages ({nv:,}); common {len(common)}')
A = np.array([a[h] for h in common]); V = np.array([v[h] for h in common])
nbytes = A[:, 1].sum()
for k, name in ((2, 'final'), (3, 'tf'), (4, 'fxcm'), (5, 'ppmd')):
    da, dv = A[:, k].sum(), V[:, k].sum()
    diff = V[:, k] - A[:, k]
    se = diff.std(ddof=1) * np.sqrt(len(diff))
    print(f'{name:6s} control {da/8:12,.0f} B  variant {dv/8:12,.0f} B  delta {(dv-da)/8:+10,.0f} B '
          f'({(dv-da)/da:+.3%})  +- {se/8:,.0f} B (1 s.e., page-level)   {nbytes:,} stream bytes')
# position check: mean relative position of the common pages in each run
pa = A[:, 0].mean(); pv = V[:, 0].mean()
print(f'mean start offset of common pages: control {pa:,.0f}  variant {pv:,.0f}')
