#!/usr/bin/env python3
"""Slot 24: re-rank every deployable QAT arm with the measured proxy slope (standard library).

Usage: l1_slope_rerank.py SLOPES.json [s_lo s_hi]
  SLOPES.json from l1_slope_report.py (per-arm article slope + bootstrap CI).  Arms without an L1 dump use the
  pooled slope of the uniform-grid size-term arms (p2l2x20, l3x20, p2l26x); [s_lo, s_hi] is the systematic band
  applied to every arm for the full-stream extrapolation (default 0.71..0.83, see docs/notes/24-proxy-slope.md).
dS = s * dCE * N / 8 + 2 * dC vs shipped; S = 93,388,956 + dS.
"""
import json
import math
import sys

N8 = 487_298_491 / 8
S0, AWARD = 93_388_956, 92_455_066
SHIP_CE, SHIP_C = 1.405072, 3_744_629
ARMS = [  # name, strict bits/token (full package), container bytes  (board/scoreboard.tsv, slot 04)
    ('p2l2x20', 1.413714, 3_483_102), ('p2l15x', 1.407484, 3_689_213), ('p2l26x', 1.421066, 3_321_868),
    ('l2x20', 1.413412, 3_502_704), ('l1x20', 1.402242, 3_985_818), ('l3x20', 1.426297, 3_252_482),
    ('l2x40', 1.417104, 3_430_685), ('sgn1', 1.405880, 4_015_935), ('sgn2', 1.460010, 3_010_692),
    ('shipcont', 1.403667, 3_884_548), ('shipc-l2x', 1.406676, 3_724_695), ('shipc-l3x', 1.411132, 3_634_005),
    ('qat5-ctl', 1.398522, 4_384_454), ('qat5-l0', 1.397971, 4_418_612), ('qat5-l3x', 1.411670, 3_695_461),
]
LAMBDA = {'p2l15x': 4.05e-9, 'p2l2x20': 5.4e-9, 'p2l26x': 7.0e-9}


def main():
    sl = json.load(open(sys.argv[1]))
    lo_b, hi_b = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.71, 0.83)
    pool = sl.get('_pooled', {}).get('s')
    if pool is None:
        raise SystemExit('slopes json has no _pooled entry')
    print(f'pooled slope (uniform size-term arms) {pool:.3f}; systematic band {lo_b:.2f}..{hi_b:.2f}')
    print(f"{'arm':10s} {'dCE':>9s} {'dC B':>10s} {'s used':>7s} {'proxy0.93 KB':>12s} {'measured KB':>11s} "
          f"{'band KB':>17s} {'S':>12s}")
    rows = []
    for n, ce, c in ARMS:
        dce, dc = ce - SHIP_CE, c - SHIP_C
        s = sl[n]['s'] if n in sl else pool
        f = lambda x: (x * dce * N8 + 2 * dc) / 1e3
        a, b = sorted((f(lo_b), f(hi_b)))
        rows.append((f(s), n, dce, dc, s, f(0.93), a, b))
    for m, n, dce, dc, s, p, a, b in sorted(rows):
        print(f"{n:10s} {dce:+9.6f} {dc:+10,d} {s:7.3f}{'*' if n in sl else ' '} {p:+12.1f} {m:+11.1f} "
              f"[{a:+7.1f},{b:+7.1f}] {S0 + m * 1e3:12,.0f}")
    print('* = the arm\'s own L1 slope; others: pooled')
    print(f'award line: dS <= {(AWARD - S0) / 1e3:+.1f} KB')
    # parent2 lambda bracket: quadratic in log lambda with the measured slope
    pts = [(math.log(LAMBDA[n]), m) for m, n, *_ in rows if n in LAMBDA]
    (x1, y1), (x2, y2), (x3, y3) = sorted(pts)
    den = (x1 - x2) * (x1 - x3) * (x2 - x3)
    A = (x3 * (y2 - y1) + x2 * (y1 - y3) + x1 * (y3 - y2)) / den
    B = (x3 ** 2 * (y1 - y2) + x2 ** 2 * (y3 - y1) + x1 ** 2 * (y2 - y3)) / den
    C = (x2 * x3 * (x2 - x3) * y1 + x3 * x1 * (x3 - x1) * y2 + x1 * x2 * (x1 - x2) * y3) / den
    xo = -B / (2 * A)
    print(f'parent2 lambda bracket, measured slope: optimum lambda {math.exp(xo):.2e}, dS {A * xo * xo + B * xo + C:+.1f} KB')


if __name__ == '__main__':
    main()
