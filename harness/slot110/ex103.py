#!/usr/bin/env python3
"""Slot 110 gate 4: extrapolate T103 stage-0 tagged mass from the window to the full stream.

    python3 ex103.py t103.json [ARTICLE_MB]

Window = slot 43's dump from the article start to 19.8 % of the stream.  Full-stream article coded bytes:
ARTICLE_MB (default 76.4 = articles 1 + 2, docs/notes/109-ten-percent-swarm/brief.md 'By zone'); the other zones
(census/image/Wikipedia/disambiguation 4.8 MB, calendar 0.92 MB) are added at the window's share as an upper bound.
Two models per row: flat (share of the last window decile) and log-growth (share = u + v ln(document index), fitted on
the 10 deciles, integrated over the full article zone assuming documents per coded byte stay as in the window).
"""
import json
import math
import sys

r = json.load(open(sys.argv[1]))
ART = float(sys.argv[2]) if len(sys.argv) > 2 else 76.4
OTHER = 4.8 + 0.92
nd = r['documents']
win = r['article_final_MB']
nfull = nd * ART / win
print(f"window: {nd:,} documents, {win:.2f} MB coded; full article zone {ART} MB => ~{nfull:,.0f} documents")
print("T\tvariant\twindow_MB\tshare\tfull_flat_MB\tfull_loggrowth_MB")
out = {}
for k, v in r['rows'].items():
    dec = v['decile_share']
    xs = [math.log(nd * (i + 0.5) / 10) for i in range(10)]
    mx, my = sum(xs) / 10, sum(dec) / 10
    vv = sum((x - mx) * (y - my) for x, y in zip(xs, dec)) / sum((x - mx) ** 2 for x in xs)
    u = my - vv * mx
    flat = dec[-1] * (ART + OTHER)
    # integrate share(n) over the full zone: n runs 1..nfull uniformly in coded bytes
    steps = 2000
    tot = 0.0
    for i in range(steps):
        n = nfull * (i + 0.5) / steps
        tot += max(0.0, min(1.0, u + vv * math.log(max(n, 1.0))))
    grow = tot / steps * ART + dec[-1] * OTHER
    out[k] = (flat, grow)
    print(f"{v['T']}\t{v['variant']}\t{v['tagged_MB']:.3f}\t{v['share']:.4f}\t{flat:.2f}\t{grow:.2f}")
json.dump(out, open(sys.argv[1].replace('.json', '_extrap.json'), 'w'), indent=1)
