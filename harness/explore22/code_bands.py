"""Slot 22: payload share by dictionary-code band (exact final cost from an L1 dump, 24-B records).
Code plan (upstream src/preprocess/dictionary.cpp CodeWord): rank<80: 1 byte 0x80+r; <3920: 0xD0+..,0x80+..;
<44880 (band 3): 0xF0+.., 0xD0+.., 0x80+..; else (band 4): 0xF0+.., 0xF0+.., 0x80+..  Escape 0x0C."""
import sys
import numpy as np
dt = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
d = np.fromfile(sys.argv[1], dtype=dt)
lo = int(sys.argv[2]) if len(sys.argv) > 2 else 18_930_000
d = d[d['pos'] >= lo]
c = d['c'].tolist()
n = len(c)
cls = np.zeros(n, np.int8)
# classes: 0 other, 1 code1, 2 b2 lead, 3 b2 last, 4 b3 lead, 5 b3 mid, 6 b3 last, 7 b4 lead, 8 b4 mid, 9 b4 last,
# 10 space before a code (or before case mark + code), 11 case mark, 12 lowercase letter, 13 escape/escaped
names = ['other', 'code1', 'b2 lead', 'b2 last', 'b3 lead', 'b3 mid', 'b3 last', 'b4 lead', 'b4 mid', 'b4 last',
         'space<code', 'case mark', 'letter', 'escape']
i = 0
while i < n:
    b = c[i]
    if b == 0x0C:
        cls[i] = 13
        if i + 1 < n: cls[i + 1] = 13
        i += 2; continue
    if 0x80 <= b < 0xD0:
        cls[i] = 1; i += 1; continue
    if b >= 0xD0 and (i + 1 >= n or c[i + 1] < 0xD0):   # 2-byte code (band 2 leads span 0xD0-0xFF)
        cls[i] = 2
        if i + 1 < n: cls[i + 1] = 3
        i += 2; continue
    if b >= 0xF0:
        if i + 1 < n and c[i + 1] >= 0xF0:
            cls[i] = 7; cls[i + 1] = 8
            if i + 2 < n: cls[i + 2] = 9
        else:
            cls[i] = 4
            if i + 1 < n: cls[i + 1] = 5
            if i + 2 < n: cls[i + 2] = 6
        i += 3; continue
    if b in (0x40, 0x07, 0x06): cls[i] = 11
    elif 97 <= b <= 122: cls[i] = 12
    i += 1
cc = np.array(c, np.uint8)
nxt = np.roll(cls, -1); nxt2 = np.roll(cls, -2)
sp = (cc == 0x20) & (np.isin(nxt, [1, 2, 4, 7]) | ((nxt == 11) & np.isin(nxt2, [1, 2, 4, 7])))
cls[sp & (cls == 0)] = 10
live = (d['fl'] & 1) == 1
print(f'rows {n:,} (pos >= {lo:,}), transformer live {live.mean():.1%}')
fin = d['fin'].astype(np.float64); tf = d['tf'].astype(np.float64)
F = fin.sum(); T = tf.sum()
print(f'total final {F/8:,.0f} B ({F/n:.4f} b/row), tf-alone {T/8:,.0f} B ({T/n:.4f})')
print(f'{"class":12s} {"rows%":>7s} {"final%":>7s} {"tf%":>7s} {"fin b/row":>9s} {"tf b/row":>9s}')
for k, nm in enumerate(names):
    m = cls == k
    if m.sum() == 0: continue
    print(f'{nm:12s} {m.mean():7.2%} {fin[m].sum()/F:7.2%} {tf[m].sum()/T:7.2%} {fin[m].mean():9.3f} {tf[m].mean():9.3f}')
for grp, ks in (('band3+4 (rank>=3920) all bytes', [4, 5, 6, 7, 8, 9]), ('band2 all', [2, 3]), ('codes all', [1, 2, 3, 4, 5, 6, 7, 8, 9])):
    m = np.isin(cls, ks)
    print(f'{grp}: rows {m.mean():.2%}, final {fin[m].sum()/8:,.0f} B = {fin[m].sum()/F:.2%}, tf {tf[m].sum()/T:.2%}')
w3 = (cls == 4).sum(); w4 = (cls == 7).sum(); w2 = (cls == 2).sum(); w1 = (cls == 1).sum()
print(f'word tokens: band1 {w1:,} band2 {w2:,} band3 {w3:,} band4 {w4:,}; bits per band3 word '
      f'{fin[np.isin(cls,[4,5,6])].sum()/max(w3,1):.2f}, band4 word {fin[np.isin(cls,[7,8,9])].sum()/max(w4,1):.2f}, '
      f'band2 word {fin[np.isin(cls,[2,3])].sum()/max(w2,1):.2f}')
np.save(sys.argv[3] if len(sys.argv) > 3 else 'cls.npy', cls)
