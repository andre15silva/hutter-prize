#!/usr/bin/env python3
"""Slot 104 (J126): can causal contexts concentrate the skip path's surprises?

skip_screen.py --bits l1_bits.bin --bytes l1_dump.bin --out OUT.json [--max-records N] [--chunk N]

Input: slot 45's wide per-bit dump (l1_dump.h, -DL1_DUMP_WIDE=1, 96 B per coded bit) and the per-byte dump of the
same run (24 B per stream byte). Skip bits = flags b0 (adaptive-depth skip) and not b1 (byte-mixer override).
side = sign of the dumped final logit (the coder's actual split, i.e. after the floor stage and the SEMCACHE/Treff
end stages); q = the final's probability of the other side; error = bit != side.
Arm = multiplicative recalibration q' = min(q * r_cell, 0.5), r_cell = (k + a) / (E + a) with k errors and E = sum q
in the cell, counted on the OTHER fold (2-fold cross-fit, alternate 1,000,000-byte blocks of stream position), or
prequentially (counts of earlier skip bits only, empty tables at the slice start). Scored as the exact code length of
the true bit, against the final's code length on the same bits. Pre-registered in board/slots/104-skip-path.md.
"""
import argparse
import itertools
import json
import math
import time

import numpy as np

LN2 = math.log(2.0)
WIDE = np.dtype([('pos', '<u4'), ('ctx', 'u1'), ('bit', 'u1'), ('live', 'u1'), ('fl', 'u1'),
                 ('fin', '<f4'), ('m1', '<f4'), ('ppred', '<f4'), ('pbitl', '<f4'), ('pfloor', '<f4'),
                 ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4'), ('bz', '<f4'), ('row', '<i2', (24,)), ('pad', '<u4')])
BYTE = np.dtype([('pos', '<u4'), ('byte', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
                 ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
assert WIDE.itemsize == 96 and BYTE.itemsize == 24

BP = np.zeros(256, np.int64)
for c in range(1, 256):
    BP[c] = int(math.floor(math.log2(c)))
# previous-byte class: 0 space/newline/tab, 1 ASCII letter or digit, 2 >= 0x80, 3 anything else
WCLS = np.full(256, 3, np.uint8)
for c in b' \n\t\r':
    WCLS[c] = 0
for c in range(256):
    ch = chr(c)
    if c < 128 and ch.isalnum():
        WCLS[c] = 1
    if c >= 128:
        WCLS[c] = 2

FEAT_LEVELS = {'agr3': 4, 'match': 3, 'agr4': 5, 'tfs': 5, 'prevc': 5, 'since': 5, 'wst': 4, 'curc': 4}


def bitcost(logit, bit):
    """-log2 P(bit) for natural logit of P(1), float64"""
    s = np.where(bit == 1, logit, -logit).astype(np.float64)
    return np.logaddexp(0.0, -s) / LN2


def load(a):
    t0 = time.time()
    bm = np.memmap(a.bytes, BYTE, mode='r')
    d = np.memmap(a.bits, WIDE, mode='r')
    n = len(d) if a.max_records <= 0 else min(len(d), a.max_records)
    p_first, p_last = int(d[0]['pos']), int(d[n - 1]['pos'])
    lo = max(p_first - 1, 0)
    bseg = np.array(bm[lo:p_last + 1])
    assert np.array_equal(bseg['pos'].astype(np.int64), np.arange(lo, p_last + 1)), 'per-byte dump pos != index'
    byte_of = bseg['byte']
    bcost = bseg['fin'].astype(np.float64)
    mb, ml = bseg['mb'], bseg['ml']
    del bseg

    st = dict(n_records=0, n_skip=0, n_ovr=0, n_live=0, cost_all=0.0, cost_skip=0.0, cost_live=0.0,
              n_skip_live=0, cost_skip_live=0.0, n_err=0, cost_err=0.0, n_surp4_all=0)
    keep = {k: [] for k in ['q', 'err', 'side', 'blk', 'base', 'pos', 'agr3', 'match', 'agr4', 'tfs', 'prevc',
                            'since', 'wst', 'curc', 'bz', 'fin', 'pfloor']}
    last_surp = -10 ** 15      # global record index of the last coded bit that cost > 4 bits
    carry_pos, carry_cost = -1, 0.0
    g0 = 0
    for s0 in range(0, n, a.chunk):
        r = np.array(d[s0:min(n, s0 + a.chunk)])
        m = len(r)
        pos = r['pos'].astype(np.int64)
        bit = r['bit'].astype(np.int64)
        fin = r['fin'].astype(np.float64)
        c = bitcost(fin, bit)
        fl = r['fl']
        live = r['live'] == 1
        skip = ((fl & 1) > 0) & ((fl & 2) == 0)
        st['n_records'] += m
        st['n_skip'] += int(skip.sum())
        st['n_ovr'] += int(((fl & 2) > 0).sum())
        st['n_live'] += int(live.sum())
        st['cost_all'] += float(c.sum())
        st['cost_skip'] += float(c[skip].sum())
        st['cost_live'] += float(c[live].sum())
        st['n_skip_live'] += int((skip & live).sum())
        st['cost_skip_live'] += float(c[skip & live].sum())
        surp = c > 4.0
        st['n_surp4_all'] += int(surp.sum())
        gidx = g0 + np.arange(m, dtype=np.int64)
        ls = np.maximum.accumulate(np.where(surp, gidx, -10 ** 15))
        ls = np.maximum(ls, last_surp)
        ls_before = np.empty(m, np.int64)
        ls_before[0] = last_surp
        ls_before[1:] = ls[:-1]
        last_surp = int(ls[-1])
        since = gidx - ls_before - 1
        # cost so far in this byte (coded bits of the same pos before this one)
        cs = np.cumsum(c)
        start = np.ones(m, bool)
        start[1:] = pos[1:] != pos[:-1]
        grp = np.cumsum(start) - 1
        gstart_idx = np.nonzero(start)[0]
        before_group = np.where(gstart_idx > 0, cs[gstart_idx - 1], 0.0)
        excl = cs - c
        curc = excl - before_group[grp]
        if pos[0] == carry_pos:            # byte continues from the previous chunk
            first = grp == 0
            curc[first] += carry_cost
        carry_cost = float((curc[-1] + c[-1]))
        carry_pos = int(pos[-1])
        g0 += m

        k = np.nonzero(skip)[0]
        if len(k) == 0:
            continue
        rr = r[k]
        p = pos[k]
        f = fin[k]
        side = (f > 0).astype(np.int64)
        sg = np.where(side == 1, 1.0, -1.0)
        q = 1.0 / (1.0 + np.exp(np.abs(f)))
        err = bit[k] != side
        st['n_err'] += int(err.sum())
        st['cost_err'] += float(c[k][err].sum())
        ctx = rr['ctx'].astype(np.int64)
        bp = BP[np.maximum(ctx, 1)]
        af = np.abs(f)
        fbin = np.digitize(af, [8.0, 9.0, 11.0])
        base = (side * 8 + bp) * 4 + fbin
        agr3 = ((rr['tf'] * sg > 0).astype(np.int64) + (rr['fx'] * sg > 0) + (rr['pp'] * sg > 0))
        bi = p - lo
        mbv = mb[bi].astype(np.int64)
        mlv = ml[bi].astype(np.int64)
        onpath = (mlv > 0) & (((0x100 | mbv) >> (8 - bp)) == ctx)
        mbit = (mbv >> (7 - bp)) & 1
        match = np.where(onpath, np.where(mbit == side, 1, 2), 0)
        agr4 = agr3 + (match == 1)
        tfs = np.digitize(rr['tf'].astype(np.float64) * sg, [-2.0, 2.0, 6.0, 10.0])
        prevc = np.digitize(bcost[bi - 1], [0.05, 0.5, 2.0, 6.0])
        sinceb = np.digitize(since[k], [8, 32, 256, 2048])
        wst = WCLS[byte_of[bi - 1]]
        curcb = np.digitize(curc[k], [0.01, 0.3, 2.0])
        blk = (p // 1_000_000) & 1
        for name, v in [('q', q), ('err', err), ('side', side.astype(np.uint8)), ('blk', blk.astype(np.uint8)),
                        ('base', base.astype(np.uint8)), ('pos', p.astype(np.uint32)),
                        ('agr3', agr3.astype(np.uint8)), ('match', match.astype(np.uint8)),
                        ('agr4', agr4.astype(np.uint8)), ('tfs', tfs.astype(np.uint8)),
                        ('prevc', prevc.astype(np.uint8)), ('since', sinceb.astype(np.uint8)),
                        ('wst', wst.astype(np.uint8)), ('curc', curcb.astype(np.uint8)),
                        ('bz', rr['bz'].astype(np.float32)), ('fin', f.astype(np.float32)),
                        ('pfloor', rr['pfloor'].astype(np.float32))]:
            keep[name].append(v)
        print('chunk %d..%d  skip %d  err %d  %.0f s' % (s0, s0 + m, len(k), int(err.sum()), time.time() - t0),
              flush=True)
    X = {k: np.concatenate(v) for k, v in keep.items()}
    st['pos_range'] = [p_first, p_last]
    return X, st


def arm_cost(q, err, r):
    qn = np.minimum(q * r, 0.5)
    ce = float(-np.log(qn[err]).sum() / LN2)
    cc = float(-np.log1p(-qn[~err]).sum() / LN2)
    return ce + cc


def cells_of(X, feats, use_base):
    cell = X['base'].astype(np.int64) if use_base else X['side'].astype(np.int64)
    n = 64 if use_base else 2
    for f in feats:
        cell = cell * FEAT_LEVELS[f] + X[f]
        n *= FEAT_LEVELS[f]
    return cell, n


def crossfit_r(cell, n, X, a):
    q, err, blk = X['q'], X['err'], X['blk']
    r = np.empty(len(q))
    for fold in (0, 1):
        tr = blk != fold
        k = np.bincount(cell[tr], weights=err[tr].astype(np.float64), minlength=n)
        E = np.bincount(cell[tr], weights=q[tr], minlength=n)
        te = ~tr
        r[te] = ((k + a) / (E + a))[cell[te]]
    return r


def preq_r(cell, X, a):
    """prequential: counts of earlier skip bits in the same cell (records are in stream order)"""
    q, err = X['q'], X['err']
    o = np.argsort(cell, kind='stable')
    cs = cell[o]
    start = np.ones(len(cs), bool)
    start[1:] = cs[1:] != cs[:-1]
    gi = np.cumsum(start) - 1
    s_idx = np.nonzero(start)[0]
    r = np.empty(len(q))
    xk = err[o].astype(np.float64)
    ek = np.cumsum(xk) - xk                 # exclusive running sums over the sorted order
    kk = ek - ek[s_idx][gi]
    del xk, ek
    xq = q[o]
    eE = np.cumsum(xq) - xq
    EE = eE - eE[s_idx][gi]
    r[o] = (kk + a) / (EE + a)
    return r


def per_bit_cost(q, err, r):
    qn = np.minimum(q * r, 0.5)
    return np.where(err, -np.log(qn), -np.log1p(-qn)) / LN2


def feature_table(X):
    out = {}
    nb, ne = len(X['q']), int(X['err'].sum())
    Eq = X['q'].sum()
    for f, L in FEAT_LEVELS.items():
        rows = []
        for v in range(L):
            m = X[f] == v
            rows.append(dict(v=v, bits_pct=100.0 * m.sum() / nb, err_pct=100.0 * X['err'][m].sum() / max(ne, 1),
                             k=int(X['err'][m].sum()), E=float(X['q'][m].sum()),
                             ratio_k_over_E=float(X['err'][m].sum() / max(X['q'][m].sum(), 1e-12))))
        out[f] = rows
    out['_global_k_over_E'] = float(ne / Eq)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bits', required=True)
    ap.add_argument('--bytes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-records', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=8_000_000)
    a = ap.parse_args()
    t0 = time.time()
    X, st = load(a)
    q, err = X['q'], X['err']
    C_final = float((-np.log(q[err])).sum() / LN2 + (-np.log1p(-q[~err])).sum() / LN2)
    res = dict(args=vars(a), stats=st, n_skip=len(q), n_err=int(err.sum()), C_final_skip=C_final)
    st['skip_bits_pct'] = 100.0 * st['n_skip'] / st['n_records']
    st['skip_cost_pct'] = 100.0 * st['cost_skip'] / st['cost_all']
    st['skip_cost_pct_of_live'] = 100.0 * st['cost_skip_live'] / max(st['cost_live'], 1e-9)
    st['err_rate'] = st['n_err'] / max(st['n_skip'], 1)
    st['bits_per_err'] = st['cost_err'] / max(st['n_err'], 1)
    st['err_share_of_skip_cost'] = st['cost_err'] / max(st['cost_skip'], 1e-9)
    st['slice_bytes'] = st['pos_range'][1] - st['pos_range'][0] + 1
    print(json.dumps(st, indent=1), flush=True)
    res['features'] = feature_table(X)
    # floor-stage-only cross-check: how much do the SEMCACHE end stages move skip bits (pfloor vs final)
    pf = X['pfloor'].astype(np.float64)
    side = X['side'].astype(np.int64)
    bit = np.where(err, 1 - side, side)
    res['C_pfloor_skip'] = float(bitcost(pf, bit).sum())
    res['C_gate_skip'] = float(bitcost(X['bz'].astype(np.float64), bit).sum())
    del pf, bit

    A = (2.0, 8.0, 32.0)
    arms = {}

    def run(name, feats, use_base, preq=False):
        cell, n = cells_of(X, feats, use_base)
        best = None
        out = {}
        for aa in A:
            r = preq_r(cell, X, aa) if preq else crossfit_r(cell, n, X, aa)
            cst = arm_cost(q, err, r)
            out['a%g' % aa] = cst
            if best is None or cst < best[1]:
                best = (aa, cst)
        out['best_a'] = best[0]
        out['best'] = best[1]
        out['cells'] = n
        out['gain_pct_vs_final'] = 100.0 * (C_final - best[1]) / C_final
        arms[name] = out
        print('%-28s cells %6d  best a %4g  cost %.1f  gain %.3f %%  (%.0f s)' %
              (name, n, best[0], best[1], out['gain_pct_vs_final'], time.time() - t0), flush=True)
        return best[1]

    run('arm0_base', [], True)
    run('arm0_side', [], False)
    F = list(FEAT_LEVELS)
    for f in F:
        run('base+' + f, [f], True)
        run(f, [f], False)
    for f1, f2 in itertools.combinations(F, 2):
        if {f1, f2} & {'agr3', 'agr4'} == {'agr3', 'agr4'} or {f1, f2} == {'agr4', 'match'}:
            continue                       # nested features
        run('base+%s+%s' % (f1, f2), [f1, f2], True)
        run('%s+%s' % (f1, f2), [f1, f2], False)
    C0 = min(C_final, arms['arm0_base']['best'], arms['arm0_side']['best'])
    two = {k: v for k, v in arms.items() if k.count('+') == (2 if k.startswith('base+') else 1)}
    bname = min(two, key=lambda k: two[k]['best'])
    G = C0 - two[bname]['best']
    res['arms'] = arms
    res['best_two_feature_arm'] = bname
    res['G_bits'] = G
    res['G_pct_of_skip_cost'] = 100.0 * G / C_final
    res['kill_line_pct'] = 3.0
    res['verdict'] = 'pass' if res['G_pct_of_skip_cost'] >= 3.0 else 'kill'
    # spread over 1-MB blocks of the best two-feature arm's gain vs the final (cross-fit, its best a)
    feats = [x for x in bname.replace('base+', '').split('+') if x]
    cell, n = cells_of(X, feats, bname.startswith('base+'))
    d = per_bit_cost(q, err, np.ones(len(q))) - per_bit_cost(q, err, crossfit_r(cell, n, X, arms[bname]['best_a']))
    bk = (X['pos'] // 1_000_000).astype(np.int64)
    bk -= bk.min()
    g = np.bincount(bk, weights=d)
    res['best_arm_block_gain_bits'] = g.tolist()
    res['best_arm_gain_se_bits'] = float(g.std(ddof=1) * math.sqrt(len(g)))
    del d, cell
    # prequential check of the best arms and arm0
    pre = {}
    for nm in ['arm0_base', 'arm0_side', bname] + sorted(two, key=lambda k: two[k]['best'])[1:4]:
        feats = [x for x in nm.replace('base+', '').split('+') if x and not x.startswith('arm0')]
        use_base = nm.startswith('base+') or nm == 'arm0_base'
        cell, n = cells_of(X, feats, use_base)
        pre[nm] = {('a%g' % aa): arm_cost(q, err, preq_r(cell, X, aa)) for aa in A}
        pre[nm]['best'] = min(pre[nm].values())
        pre[nm]['gain_pct_vs_final'] = 100.0 * (C_final - pre[nm]['best']) / C_final
        print('preq %-28s gain %.3f %%' % (nm, pre[nm]['gain_pct_vs_final']), flush=True)
    res['prequential'] = pre
    res['seconds'] = time.time() - t0
    print('BEST two-feature arm %s: G = %.1f bits = %.3f %% of skip cost (kill < 3 %%) -> %s' %
          (bname, G, res['G_pct_of_skip_cost'], res['verdict']), flush=True)
    with open(a.out, 'w') as fo:
        json.dump(res, fo, indent=1)


if __name__ == '__main__':
    main()
