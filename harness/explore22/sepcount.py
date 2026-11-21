"""Slot 22 sepfold: exact row arithmetic of separator elision on the whole coder stream (ppmd-bytes.uint8 =
coder stream after the 13,023,920-position gate) and the cost of the affected rows in the L1 dump region.
word start = code lead byte (0x80-0xFF, not escaped, not inside a code) or case mark (0x40/0x07) directly before one.
Folded form: a word start implies one preceding space; a glue mark replaces 'no space before this word start'."""
import sys
import numpy as np
dt = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])


def classify(c):
    """returns per-byte role: 0 other, 1 code lead, 2 code continuation, 3 case mark before code, 4 escape pair"""
    n = len(c)
    role = np.zeros(n, np.int8)
    cl = c.tolist()
    i = 0
    while i < n:
        b = cl[i]
        if b == 0x0C:
            role[i] = 4
            if i + 1 < n: role[i + 1] = 4
            i += 2; continue
        if b >= 0x80:
            role[i] = 1
            L = 1 if b < 0xD0 else (2 if (i + 1 >= n or cl[i + 1] < 0xD0) else 3)
            for k in range(1, L):
                if i + k < n: role[i + k] = 2
            i += L; continue
        i += 1
    cm = np.isin(c, [0x40, 0x07])
    nxt = np.zeros(n, bool); nxt[:-1] = role[1:] == 1
    role[cm & nxt & (role == 0)] = 3
    return role


def stats(c, role):
    n = len(c)
    ws = (role == 3) | ((role == 1) & ~np.concatenate([[False], role[:-1] == 3]))
    prev_sp = np.concatenate([[False], c[:-1] == 0x20])
    sp_before = ws & prev_sp
    return n, int(ws.sum()), int(sp_before.sum()), ws, sp_before


tok = np.fromfile(sys.argv[1], np.uint8)
bm = np.unpackbits(np.fromfile(sys.argv[4], np.uint8), bitorder='little').astype(bool)
used = np.nonzero(bm)[0]
print(f'vocab bitmap: {len(used)} byte values used')
lut = np.zeros(256, np.uint8); lut[:len(used)] = used
s = lut[tok]
role = classify(s)
n, nws, nsp, ws, spb = stats(s, role)
print(f'whole stream (after gate): {n:,} rows; word starts {nws:,}; with a space directly before {nsp:,} '
      f'({nsp/nws:.1%}); without {nws-nsp:,}')
print(f'separator elision: -{nsp:,} space rows, +{nws-nsp:,} glue marks => net {-(nsp-(nws-nsp)):+,} rows '
      f'({-(nsp-(nws-nsp))/n:+.2%})')
# which byte precedes word starts that have no space
prev = np.concatenate([[0], s[:-1]])
pb = prev[ws & ~spb]
vals, cnt = np.unique(pb, return_counts=True)
o = np.argsort(-cnt)[:15]
print('bytes before a word start without space:', ', '.join(f'{vals[k]!r}:{cnt[k]/len(pb):.1%}' for k in o))
# all spaces: how many are before word starts
print(f'all space rows {int((s==0x20).sum()):,}; of them before a word start {nsp/(s==0x20).sum():.1%}')

# costs in the dump region
d = np.fromfile(sys.argv[2], dtype=dt)
lo = 18_930_000
d = d[d['pos'] >= lo]
c = d['c']
g = int(sys.argv[3]) if len(sys.argv) > 3 else 13_023_920
k0 = int(d['pos'][0]) - g
print('dump/stream alignment check:', bool((s[k0:k0 + len(c)] == c).all()))
r2 = classify(c)
_, nws2, nsp2, ws2, spb2 = stats(c, r2)
fin = d['fin'].astype(np.float64); tf = d['tf'].astype(np.float64)
F = fin.sum()
spr = np.zeros(len(c), bool); spr[:-1] = spb2[1:]   # the space rows themselves
print(f'dump region {len(c):,} rows: space-before-word rows {spr.sum():,} ({spr.mean():.2%} of rows) cost final '
      f'{fin[spr].sum()/8:,.0f} B ({fin[spr].sum()/F:.2%}), {fin[spr].mean():.3f} b/row, tf {tf[spr].mean():.3f}')
nos = ws2 & ~spb2
print(f'word starts without space {nos.sum():,} ({nos.mean():.2%} of rows); word-start rows cost final '
      f'{fin[ws2].mean():.3f} b/row (with space before {fin[ws2 & spb2].mean():.3f}, without {fin[nos].mean():.3f})')
