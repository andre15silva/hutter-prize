#!/usr/bin/env python3
"""Slot 10: read the share_proxy.py results, fit L = a + b ln N over the untied arms (A, A seed 1, A6, B),
place each sharing arm on that curve (N_eff) and convert to the real model.

  python3 share_analyse.py $HP_WORK/runs/10-computable/share/*.json
"""
import json, math, sys
from collections import defaultdict

R = defaultdict(list)
for p in sys.argv[1:]:
    d = json.load(open(p))
    tag = p.rsplit('/', 1)[-1].rsplit('_', 1)[0]
    R[tag].append(d)

rows = []
for tag, ds in sorted(R.items()):
    d = ds[-1]
    rows.append((tag, d['arm'], d['L'], d['shipped_params'], d['bpc_train'], d['bpc_heldout'], d['train_seconds']))
print('tag\tarm\tL\tshipped_params\tbpc_train\tbpc_heldout\ttrain_s')
for r in rows:
    print('%s\t%s\t%d\t%d\t%.4f\t%.4f\t%.0f' % r)

for col, name in ((4, 'train'), (5, 'heldout')):
    untied = [(math.log(r[3]), r[col]) for r in rows if r[1] in ('A', 'B')]
    n = len(untied)
    mx = sum(x for x, _ in untied) / n; my = sum(y for _, y in untied) / n
    b = sum((x - mx) * (y - my) for x, y in untied) / sum((x - mx) ** 2 for x, _ in untied)
    a = my - b * mx
    print(f'\n[{name}] untied fit: L = {a:.4f} + ({b:.4f}) ln N over {n} arms '
          f'(dL/dlnN = {b:.4f} bpc, relative {b / my:.4f})')
    for r in rows:
        if r[1] in ('C', 'D', 'E'):
            neff = math.exp((r[col] - a) / b)
            print(f'  {r[0]}: shipped {r[3]:,}  L {r[col]:.4f}  N_eff {neff:,.0f}  N_eff/N_shipped {neff / r[3]:.3f}')
    # Real model: blocks hold ~3.66 MB of the 3.74 MB container; sharing half of them saves ~1.83 MB x 2 of S.
    # Delta CE (bits/token) = -beta * ln(N_eff/N_full); 56.65 MB of S per bit/token (0.93 x 487.3 M / 8).
    for rel_label, beta in (('Kaplan alpha 0.076 x 1.405', 0.076 * 1.405), ('proxy relative slope x 1.405', -b / my * 1.405)):
        for r in rows:
            if r[1] in ('C', 'D'):
                ratio = math.exp((r[col] - a) / b) / r[3]
                dce = beta * math.log(2 / ratio)          # unique params halve
                dS = -2 * 1.83e6 + 56.65e6 * dce
                print(f'  real-scale [{rel_label}] {r[0]}: dCE {dce:+.4f} bits/token -> dS {dS / 1e3:+,.0f} KB '
                      f'(break-even N_eff/N_shipped = {2 * math.exp(-3.66e6 / 56.65e6 / beta):.3f})')
