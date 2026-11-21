#!/usr/bin/env python3
"""Slot 24: the real proxy slope, from L1 dumps of the same coder with different weight containers.

The proxy ranks transformer changes by dS = s * dCE * N / 8 + 2 * dC with s = 0.93.  Here s is measured:
for every stream byte the L1 dump (compressor/src/l1_dump.h, 24-B records) holds the exact final coder cost and
the cost of the same coded bits under the transformer alone, fxcm and PPMd.  Between a reference run (shipped
container) and an arm run (another container, same binary otherwise) on the same stream prefix:
    s = sum(d final bits) / sum(d transformer bits)        (bits, over the same bytes)
Sum(final)/8 is the coder's output to within the coder's few bytes of flush.

Usage (numpy):  l1_slope.py OUT_PREFIX REF_DUMP label=DUMP [label=DUMP ...]
Writes OUT_PREFIX.json (all block sums) and prints the tables.  Records are compared over the common length.
"""
import json
import sys

import numpy as np

DT = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
BLOCK = 100_000                         # stream bytes per accumulation block
Q = ('fin', 'tf', 'fx', 'pp')
STRUCT = np.zeros(256, bool)            # line classes: a line whose first byte is one of these = structure
for ch in b'*#:;|!{}=<-':
    STRUCT[ch] = True
# zones of the coder stream (docs/landscape.md 1.2; MB = 1e6 B of stream)
ZONES = [('metadata blocks', 0, 13_023_920), ('text start', 13_023_920, 15_290_000),
         ('redirect block', 15_290_000, 18_930_000), ('articles 18.9-30', 18_930_000, 30_000_000),
         ('articles 30-40', 30_000_000, 40_000_000), ('articles 40-49.6', 40_000_000, 49_605_931),
         ('articles 49.6-75', 49_605_931, 75_000_000), ('articles 75-100', 75_000_000, 100_000_000),
         ('articles 100-125', 100_000_000, 125_000_000), ('articles 125-150.3', 125_000_000, 150_400_000)]
OTH_EDGES = np.array([-np.log2(0.99), -np.log2(0.9), -np.log2(0.5), 2.0, 4.0])   # min(fx,pp) cost bins
TF_EDGES = np.array([0.152, 1.0, 4.0])                                            # shipped tf cost bins


def labels(r, prev_cls):
    """Per byte: live (1) | 2*structure line | 4*oth bin (0..5) | 24*(fxcm better than PPMd)."""
    c = r['c']
    nl = np.flatnonzero(c == 10)
    # class of the line each byte belongs to: decided by the first byte after the previous newline
    start_cls = np.zeros(len(c), np.int8)
    mark = np.full(len(c), -1, np.int64)
    mark[nl[nl + 1 < len(c)] + 1] = nl[nl + 1 < len(c)] + 1
    mark = np.maximum.accumulate(mark)
    has = mark >= 0
    start_cls[has] = STRUCT[c[mark[has]]]
    start_cls[~has] = prev_cls
    last_cls = int(start_cls[-1])
    live = (r['fl'] & 1).astype(np.int64)
    fx = r['fx'].astype(np.float64); pp = r['pp'].astype(np.float64)
    oth = np.minimum(fx, pp)
    ob = np.searchsorted(OTH_EDGES, oth, side='right')
    lab = live + 2 * start_cls.astype(np.int64) + 4 * ob + 24 * (fx < pp)
    tb = live + 2 * np.searchsorted(TF_EDGES, r['tf'].astype(np.float64), side='right')
    return lab, tb, last_cls


def main():
    out, ref_path = sys.argv[1], sys.argv[2]
    arms = [a.split('=', 1) for a in sys.argv[3:]]
    mm = {'ref': np.memmap(ref_path, dtype=DT, mode='r')}
    for lab, p in arms:
        mm[lab] = np.memmap(p, dtype=DT, mode='r')
    n = min(len(m) for m in mm.values())
    names = list(mm)
    nb = (n + BLOCK - 1) // BLOCK
    NL, NT = 48, 8
    cnt = np.zeros((nb, NL)); cnt_t = np.zeros((nb, NT))
    S = {k: np.zeros((nb, len(Q), NL)) for k in names}
    St = {k: np.zeros((nb, len(Q), NT)) for k in names}
    perbyte = {k: np.zeros((nb, 4)) for k in names if k != 'ref'}   # sum dtf+, dtf-, dfin where dtf>0, dfin where dtf<0
    checks = {'records_common': int(n), 'lengths': {k: int(len(m)) for k, m in mm.items()}}
    prev_cls = 0
    bad_bytes = {k: 0 for k in names}
    for b in range(nb):
        lo, hi = b * BLOCK, min(n, (b + 1) * BLOCK)
        r = np.asarray(mm['ref'][lo:hi])
        if not (r['pos'].astype(np.int64) == np.arange(lo, hi)).all():
            raise SystemExit(f'ref positions not contiguous in block {b}')
        lab, tb, prev_cls = labels(r, prev_cls)
        cnt[b] = np.bincount(lab, minlength=NL); cnt_t[b] = np.bincount(tb, minlength=NT)
        for k in names:
            a = r if k == 'ref' else np.asarray(mm[k][lo:hi])
            if k != 'ref':
                bad_bytes[k] += int((a['c'] != r['c']).sum() + (a['pos'] != r['pos']).sum())
            for qi, q in enumerate(Q):
                w = a[q].astype(np.float64)
                S[k][b, qi] = np.bincount(lab, weights=w, minlength=NL)
                St[k][b, qi] = np.bincount(tb, weights=w, minlength=NT)
            if k != 'ref':
                dt = a['tf'].astype(np.float64) - r['tf'].astype(np.float64)
                df = a['fin'].astype(np.float64) - r['fin'].astype(np.float64)
                pz = dt > 0
                perbyte[k][b] = (dt[pz].sum(), dt[~pz].sum(), df[pz].sum(), df[~pz].sum())
    checks['stream_mismatch'] = bad_bytes
    json.dump({'block': BLOCK, 'n': int(n), 'names': names, 'Q': Q, 'cnt': cnt.tolist(), 'cnt_t': cnt_t.tolist(),
               'S': {k: v.tolist() for k, v in S.items()}, 'St': {k: v.tolist() for k, v in St.items()},
               'perbyte': {k: v.tolist() for k, v in perbyte.items()}, 'checks': checks},
              open(out + '.json', 'w'))
    print(json.dumps(checks))
    print(f"ref: final {S['ref'][:, 0].sum() / 8:,.1f} B over {n:,} records")
    for k in names:
        if k != 'ref':
            print(f"{k}: final {S[k][:, 0].sum() / 8:,.1f} B  (d {(S[k][:, 0].sum() - S['ref'][:, 0].sum()) / 8:+,.1f} B)")


if __name__ == '__main__':
    main()
