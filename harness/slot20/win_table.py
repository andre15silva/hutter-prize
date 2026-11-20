"""Slot 20: stream-weighted dCE and attention-time change of window arms (row_win output).
  python -I win_table.py <win_*.txt>...
Bucket weights = share of scored rows of the full stream by in-document position (slot 03, log
2026-11-18T16:50Z: <256 2.3 %, <512 8.1 %, <1024 19.9 %, <2048 36.9 %; the >=2048 63.1 % split
2048-4095 : >=4096 by fed-row doc lengths 18.69 : 39.68).  Attention time: 5.9 h for the four window
layers (slot 02 profile), split evenly, scaled by sum_rows min(pos+1, W) over the stream's fed rows."""
import sys, re
import numpy as np
D = np.fromfile('/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/neif2-full/pkg/doc-rows.int64', dtype=np.int64)
L = np.diff(D)
def work(W):  # sum over rows at pos 0..L-1 of min(pos+1, W)
    m = np.minimum(L, W)
    return float((m * (m + 1) / 2).sum() + ((L - m) * W).sum())
W0 = work(2048)
g = 63.1 * 18.69 / (18.69 + 39.68)
wt = np.array([2.3, 5.8, 11.8, 17.0, g, 63.1 - g]) / 100
KB_PER_MBIT = 57.0   # KB of S per 0.001 bits/token
rows = {}
for fn in sys.argv[1:]:
    for line in open(fn):
        if 'wins=' not in line: continue
        w = tuple(int(x) for x in re.search(r'wins=([\d,]+)', line).group(1).split(','))
        b = [float(x) for x in re.findall(r'p\d+_\w+=\d+:([\d.]+)', line)]
        tot = float(re.search(r'bits_per_token=([\d.]+)', line).group(1))
        rows[w] = (np.array(b), tot)
base = rows[(2048,) * 4]
print("windows (layers 3/7/11/15) | sample dCE | stream-weighted dCE | dS transformer-alone KB | d attention h | at 85-150 KB/h | net KB (+ = worse)")
for w, (b, tot) in sorted(rows.items(), key=lambda kv: kv[1][1]):
    dce = float(((b - base[0]) * wt).sum())
    dh = sum(5.9 / 4 * (work(x) / W0 - 1) for x in w)
    ds = dce * 1000 * KB_PER_MBIT
    lo, hi = dh * 85, dh * 150
    print(f"{','.join(map(str, w)):>22} | {tot - base[1]:+.5f} | {dce:+.5f} | {ds:+7.0f} | {dh:+.2f} | {lo:+.0f}..{hi:+.0f} | {ds + lo:+.0f}..{ds + hi:+.0f}")
