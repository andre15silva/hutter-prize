#!/usr/bin/env python3
"""Slot 104 follow-up diagnostic (not pre-registered as a kill test): on skip bits, the gate's own continuous
logistic costs less than the deployed floor-stage output. Split the costs (correct bits / error bits) for the gate,
the floor stage (pfloor) and the final, and score a floor stage that keeps the gate's continuous probability as its
prior: q' = q_gate * (k + a) / (E + a) per cell, prequential (counts of earlier skip bits only, empty tables at the
slice start) and cross-fitted (alternate 1,000,000-byte blocks).

skip_gate.py --bits l1_bits.bin --out OUT.json [--max-records N]
"""
import argparse
import json
import math
import sys
import time

import numpy as np

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from skip_screen import WIDE, BP, LN2, bitcost, preq_r, crossfit_r  # noqa: E402


def split_cost(logit, bit, side):
    c = bitcost(logit, bit)
    e = bit != side
    return dict(total=float(c.sum()), err=float(c[e].sum()), correct=float(c[~e].sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bits', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-records', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=8_000_000)
    a = ap.parse_args()
    t0 = time.time()
    d = np.memmap(a.bits, WIDE, mode='r')
    n = len(d) if a.max_records <= 0 else min(len(d), a.max_records)
    keep = {k: [] for k in ['bit', 'z', 'pf', 'fin', 'ctx', 'pos']}
    for s0 in range(0, n, a.chunk):
        r = np.array(d[s0:min(n, s0 + a.chunk)])
        fl = r['fl']
        k = np.nonzero(((fl & 1) > 0) & ((fl & 2) == 0))[0]
        rr = r[k]
        for nm, src in [('bit', 'bit'), ('z', 'bz'), ('pf', 'pfloor'), ('fin', 'fin'), ('ctx', 'ctx'), ('pos', 'pos')]:
            keep[nm].append(rr[src].copy())
    X = {k: np.concatenate(v) for k, v in keep.items()}
    bit = X['bit'].astype(np.int64)
    z = X['z'].astype(np.float64)
    side = (z > 0).astype(np.int64)
    res = dict(args=vars(a), n_skip=len(bit))
    res['side_disagree_final'] = int(((X['fin'] > 0).astype(np.int64) != side).sum())
    res['gate'] = split_cost(z, bit, side)
    res['pfloor'] = split_cost(X['pf'].astype(np.float64), bit, side)
    res['final'] = split_cost(X['fin'].astype(np.float64), bit, side)
    # what 16-bit quantisation alone would do to the gate (the coder's p16 = 1 + 65534 p, no floor stage)
    p = 1.0 / (1.0 + np.exp(-z))
    p16 = np.floor(1 + 65534 * p)
    del p
    res['gate_p16'] = split_cost(np.log(p16 / (65536.0 - p16)), bit, side)
    del p16
    print(json.dumps({k: res[k] for k in ['n_skip', 'side_disagree_final', 'gate', 'pfloor', 'final', 'gate_p16']},
                     indent=1), flush=True)
    err = bit != side
    q = 1.0 / (1.0 + np.exp(np.abs(z)))
    bp = BP[np.maximum(X['ctx'].astype(np.int64), 1)]
    az = np.abs(z)
    pos = X['pos'].astype(np.int64)
    del X, keep
    Xc = dict(q=q, err=err, blk=((pos // 1_000_000) & 1).astype(np.uint8))
    arms = {}
    for nm, zb in [('fine_0.25', np.clip(((az - 7.0) * 4).astype(np.int64), 0, 95)),
                   ('coarse_1.0', np.clip((az - 7.0).astype(np.int64), 0, 23)),
                   ('coarse_2.0', np.clip(((az - 7.0) / 2).astype(np.int64), 0, 11)),
                   ('none', np.zeros(len(az), np.int64))]:
        nz = int(zb.max()) + 1
        cell = (side * 8 + bp) * nz + zb
        ncell = 16 * nz
        for aa in (2.0, 8.0, 32.0):
            for mode in ('preq', 'xfit'):
                rr = preq_r(cell, Xc, aa) if mode == 'preq' else crossfit_r(cell, ncell, Xc, aa)
                qn = np.minimum(q * rr, 0.5)
                c = float(np.where(err, -np.log(qn), -np.log1p(-qn)).sum() / LN2)
                del rr, qn
                arms['%s_a%g_%s' % (nm, aa, mode)] = c
                print('%-24s %8.1f  vs pfloor %+.3f %%  vs final %+.3f %%  (%.0f s)' %
                      ('%s_a%g_%s' % (nm, aa, mode), c, 100 * (c - res['pfloor']['total']) / res['pfloor']['total'],
                       100 * (c - res['final']['total']) / res['final']['total'], time.time() - t0), flush=True)
    res['arms'] = arms
    with open(a.out, 'w') as fo:
        json.dump(res, fo, indent=1)


if __name__ == '__main__':
    main()
