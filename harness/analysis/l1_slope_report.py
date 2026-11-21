#!/usr/bin/env python3
"""Slot 24: tables from l1_slope.py's block sums (standard library + numpy).

Usage: l1_slope_report.py SUMS.json [--strict arm=dCE ...] [--cont arm=dC_bytes ...]
  dCE = full-package strict bits/token minus shipped's (1.405072); dC = container bytes minus 3,744,629.
Slope s = sum(d final) / sum(d transformer), bits over the same stream bytes, transformer-live bytes only.
"""
import json
import sys

import numpy as np

N_POS = 487_298_491
ZONES = [('metadata blocks', 0.0, 13.0), ('text start', 13.0, 15.3), ('redirect block', 15.3, 18.9),
         ('articles 18.9-30', 18.9, 30.0), ('articles 30-40', 30.0, 40.0), ('articles 40-49.6', 40.0, 49.7),
         ('articles 49.6-75', 49.7, 75.0), ('articles 75-100', 75.0, 100.0), ('articles 100-125', 100.0, 125.0),
         ('articles 125-150.3', 125.0, 150.4)]
OTH = ['p>0.99', '0.9-0.99', '0.5-0.9', '1-2 bit', '2-4 bit', '>4 bit']
TFB = ['tf<0.152', 'tf 0.152-1', 'tf 1-4', 'tf>4']


def args():
    a = sys.argv[2:]
    st, co = {}, {}
    cur = None
    for x in a:
        if x in ('--strict', '--cont'):
            cur = st if x == '--strict' else co
        else:
            k, v = x.split('=')
            cur[k] = float(v)
    return st, co


def main():
    J = json.load(open(sys.argv[1]))
    strict, cont = args()
    B = J['block']
    nb = len(J['cnt'])
    cnt = np.array(J['cnt']); S = {k: np.array(v) for k, v in J['S'].items()}
    cntt = np.array(J['cnt_t']); St = {k: np.array(v) for k, v in J['St'].items()}
    mb = (np.arange(nb) * B) / 1e6          # block start, MB
    live = (np.arange(48) % 2) == 1
    struct = ((np.arange(48) // 2) % 2) == 1
    othb = (np.arange(48) // 4) % 6
    fxb = np.arange(48) // 24
    arms = [k for k in J['names'] if k != 'ref']
    print(f"records {J['n']:,} ({J['n'] / 501_062_281:.2%} of the stream); checks {J['checks']}")
    R = S['ref']

    def d(k, qi, bm, lm):            # sum of arm - ref over blocks bm, labels lm, quantity qi (bits)
        return (S[k][bm][:, qi][:, lm] - R[bm][:, qi][:, lm]).sum()

    allb = np.ones(nb, bool)
    print('\n== whole prefix (bytes):  coder (sum final/8)  |  d fxcm, d PPMd (must be ~0: only the transformer changed)')
    print(f"ref final {R[:, 0].sum() / 8:,.0f} B")
    for k in arms:
        print(f"{k:8s} d final {d(k, 0, allb, np.ones(48, bool)) / 8:+10,.1f} B   d tf(all bytes) {d(k, 1, allb, np.ones(48, bool)) / 8:+10,.1f} B"
              f"   d fx {d(k, 2, allb, np.ones(48, bool)) / 8:+.1f}  d pp {d(k, 3, allb, np.ones(48, bool)) / 8:+.1f};"
              f"  d final on tf-off bytes {d(k, 0, allb, ~live) / 8:+.1f} B")

    print('\n== by zone, transformer-live bytes: n live | ref tf b/B | ref final b/B | per arm: d tf b/B, d final B, d tf B, slope')
    zrows = []
    for zn, z0, z1 in ZONES:
        bm = (mb >= z0 - 1e-9) & (mb < z1 - 1e-9)
        if not bm.any():
            continue
        nl = cnt[bm][:, live].sum()
        if nl == 0:
            print(f'{zn:20s} transformer off on all {cnt[bm].sum():,.0f} bytes');
            continue
        line = f"{zn:20s} {nl:11,.0f} {R[bm][:, 1][:, live].sum() / nl:.4f} {R[bm][:, 0][:, live].sum() / nl:.4f} |"
        zr = {'zone': zn, 'live': nl}
        for k in arms:
            dt, df = d(k, 1, bm, live), d(k, 0, bm, live)
            line += f" {k}: {dt / nl:+.4f} {df / 8:+8,.0f} {dt / 8:+8,.0f} s={df / dt if dt else float('nan'):.3f} |"
            zr[k] = (dt, df)
        zrows.append(zr)
        print(line)

    art = mb >= 18.9 - 1e-9
    print('\n== articles (from 18.9 MB), live bytes, by line class: structure lines start with one of * # : ; | ! { } = < -')
    for cname, cm in (('prose lines', live & ~struct), ('structure lines', live & struct)):
        nl = cnt[art][:, cm].sum()
        line = f"{cname:16s} {nl:12,.0f} ({nl / cnt[art][:, live].sum():.1%}) ref tf {R[art][:, 1][:, cm].sum() / nl:.3f} |"
        for k in arms:
            dt, df = d(k, 1, art, cm), d(k, 0, art, cm)
            line += f" {k}: dtf/B {dt / nl:+.4f} s={df / dt:.3f} |"
        print(line)

    print('\n== mechanism (articles, live): bins of the better CPU expert\'s cost min(fx,pp) and whether fxcm or PPMd is that expert')
    print('   rows share | ref tf, ref final b/B | per arm: share of d tf, share of d final, slope in the bin')
    for fb in (1, 0):
        for ob in range(6):
            cm = live & (othb == ob) & (fxb == fb)
            nl = cnt[art][:, cm].sum()
            if nl == 0:
                continue
            line = (f"{'fxcm' if fb else 'PPMd'} best, {OTH[ob]:9s} {nl / cnt[art][:, live].sum():6.1%} | "
                    f"{R[art][:, 1][:, cm].sum() / nl:.3f} {R[art][:, 0][:, cm].sum() / nl:.3f} |")
            for k in arms:
                dt, df = d(k, 1, art, cm), d(k, 0, art, cm)
                DT, DF = d(k, 1, art, live), d(k, 0, art, live)
                line += f" {k}: {dt / DT:6.1%} {df / DF:6.1%} s={df / dt if abs(dt) > 1e-6 else float('nan'):.2f} |"
            print(line)
    print('\n== mechanism: bins of the shipped transformer\'s own cost on the byte (articles, live)')
    tl = (np.arange(8) % 2) == 1
    tbin = np.arange(8) // 2
    Rt = St['ref']
    for t in range(4):
        cm = tl & (tbin == t)
        nl = cntt[art][:, cm].sum()
        line = f"{TFB[t]:12s} {nl / cntt[art][:, tl].sum():6.1%} | ref tf {Rt[art][:, 1][:, cm].sum() / nl:.3f} final {Rt[art][:, 0][:, cm].sum() / nl:.3f} |"
        for k in arms:
            A = St[k]
            dt = (A[art][:, 1][:, cm] - Rt[art][:, 1][:, cm]).sum(); df = (A[art][:, 0][:, cm] - Rt[art][:, 0][:, cm]).sum()
            line += f" {k}: s={df / dt:.3f} (d tf {dt / 8:+,.0f} B) |"
        print(line)
    print('\n== per byte sign (articles+text, all blocks): sum d tf on bytes where tf got worse / better, and d final on them')
    for k in arms:
        P = np.array(J['perbyte'][k]).sum(0)
        print(f"{k:8s} d tf+ {P[0] / 8:+,.0f} B, d tf- {P[1] / 8:+,.0f} B; d final on those bytes {P[2] / 8:+,.0f} / {P[3] / 8:+,.0f} B")

    # block bootstrap over 1 MB units of the article zone; spread over article sub-ranges
    print('\n== slope with uncertainty (articles, live bytes); bootstrap over 1-MB units (2000 draws), spread of 10-MB sub-ranges')
    rng = np.random.default_rng(24)
    U = 10   # 0.1-MB blocks per unit
    aidx = np.flatnonzero(art)
    nu = len(aidx) // U
    res = {}
    for k in arms:
        dtb = (S[k][aidx][:, 1][:, live] - R[aidx][:, 1][:, live]).sum(1)[:nu * U].reshape(nu, U).sum(1)
        dfb = (S[k][aidx][:, 0][:, live] - R[aidx][:, 0][:, live]).sum(1)[:nu * U].reshape(nu, U).sum(1)
        s = dfb.sum() / dtb.sum()
        bs = []
        for _ in range(2000):
            ii = rng.integers(0, nu, nu)
            bs.append(dfb[ii].sum() / dtb[ii].sum())
        lo, hi = np.percentile(bs, [2.5, 97.5])
        sub = []
        for j in range(0, nu, 10):
            if dtb[j:j + 10].sum() != 0 and len(dtb[j:j + 10]) >= 5:
                sub.append(dfb[j:j + 10].sum() / dtb[j:j + 10].sum())
        nl = cnt[aidx][:nu * U][:, live].sum()
        res[k] = dict(s=s, lo=lo, hi=hi, sub=sub, dtf_per_tok=dtb.sum() / nl)
        print(f"{k:8s} s = {s:.3f}  95% CI [{lo:.3f}, {hi:.3f}]  10-MB sub-ranges {' '.join(f'{x:.3f}' for x in sub)}"
              f"  | d tf/token in articles {dtb.sum() / nl:+.5f}" + (f" vs full-package strict {strict[k]:+.5f} (ratio {dtb.sum() / nl / strict[k]:.2f})" if k in strict else ''))
        res[k]['_dtb'], res[k]['_dfb'] = dtb, dfb
    POOL = [k for k in ('p2l2x20', 'l3x20', 'p2l26x') if k in res]   # uniform grid, upstream size term
    if POOL:
        dtb = sum(res[k]['_dtb'] for k in POOL); dfb = sum(res[k]['_dfb'] for k in POOL)
        bs = [dfb[ii].sum() / dtb[ii].sum() for ii in (rng.integers(0, nu, nu) for _ in range(2000))]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        sub = [dfb[j:j + 10].sum() / dtb[j:j + 10].sum() for j in range(0, nu, 10) if len(dtb[j:j + 10]) >= 5]
        res['_pooled'] = dict(s=dfb.sum() / dtb.sum(), lo=lo, hi=hi, sub=sub, arms=POOL)
        print(f"pooled {'+'.join(POOL)}: s = {dfb.sum() / dtb.sum():.3f}  95% CI [{lo:.3f}, {hi:.3f}]  "
              f"10-MB sub-ranges {' '.join(f'{x:.3f}' for x in sub)}")
    for k in list(res):
        res[k].pop('_dtb', None); res[k].pop('_dfb', None)
    if strict:
        print('\n== extrapolated dS vs shipped (KB): proxy 0.93 vs measured slope (article value, CI); dS = s*dCE*N/8 + 2*dC')
        for k in arms:
            if k not in strict or k not in cont:
                continue
            r = res[k]
            base = strict[k] * N_POS / 8
            f = lambda s: (s * base + 2 * cont[k]) / 1e3
            print(f"{k:8s} dCE {strict[k]:+.6f} dC {cont[k]:+,.0f}: proxy {f(0.93):+8.1f}  measured {f(r['s']):+8.1f}  [{f(r['lo']):+.1f}, {f(r['hi']):+.1f}]")
    json.dump(res, open(sys.argv[1].replace('.json', '') + '.slopes.json', 'w'),
              default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))


if __name__ == '__main__':
    main()
