#!/usr/bin/env python3
"""Slot 107: pre-registered conversion of the L1 min-scale arms (board/slots/107-engine-minscale.md).

  analyze107.py RUNS_DIR [--at BYTES] [--ref stream_rate.tsv] [--ctl80 DIR]

RUNS_DIR holds ms1/ ms3/ ctl99/ ms1_99/ (and/or ms4/, ms5/, ms6/) (l1_progress.tsv v2, result.env).  The b80w_fin control is slot 88's run of
the byte-identical image 88-l1-cand (--ctl80, default runs/88-xover/j1/B1; exact bytes and user instructions).
  dS = dpre + dart * F_bytes (central (a)); band 0.75*min .. 1.25*max of (a), (b) (F_stream); + 2 * dcomp9 (L1 images)
  dh = dIpre/Ipre * 1.07 h + dIart/Iart * 49.49 h * kappa; kappa 1 central, band up to the same-node
       cycle ratio / instruction ratio of the slot 99 pair (ms1_99 vs ctl99)
  BANK: dS <= -25 KB and dh <= 0.15 h (central).
Only the standard library is used."""
import argparse
import os

WIN = 501070
ART = 38 * WIN          # 19,040,660
T_PRE, T_ART = 1.07, 49.49


def load(d):
    cp = {}
    for l in open(os.path.join(d, 'l1_progress.tsv')):
        if l[0] == '#':
            continue
        f = l.rstrip('\n').split('\t')
        cp[int(f[0])] = (int(f[1]), float(f[2]), float(f[3]), float(f[6]), float(f[7]), int(f[8]), int(f[9]))
    return cp


def comp9(d):
    env = dict(l.rstrip('\n').split('=', 1) for l in open(os.path.join(d, 'result.env')) if '=' in l)
    if env.get('comp9_bytes'):
        return int(env['comp9_bytes'])
    # older runs (slot 88): the size from the build's own record
    b = os.path.join(os.environ.get('HP_WORK', ''), 'builds', env.get('build', ''), 'build.env')
    if os.path.exists(b):
        for l in open(b):
            if l.startswith('comp9_bytes='):
                return int(l.split('=', 1)[1])
    return None


def factors(ref, P):
    rows = [l.split('\t') for l in open(ref) if l[0].isdigit()]
    out = [int(r[2]) for r in rows]
    end = int(rows[-1][1])
    a, p = ART // WIN, P // WIN
    return sum(out[a:]) / sum(out[a:p]), (end - ART) / (P - ART)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs')
    ap.add_argument('--at', type=int)
    ap.add_argument('--ref', default=os.path.join(os.environ.get('HP_RUNS', ''), '02-report/stream_rate.tsv'))
    ap.add_argument('--ctl80', default=os.path.join(os.environ.get('HP_RUNS', ''), '88-xover/j1/B1'))
    a = ap.parse_args()
    arms = [k for k in ['ms1', 'ms3', 'ms4', 'ms5', 'ms6', 'ctl99', 'ms1_99'] if os.path.exists(os.path.join(a.runs, k, 'l1_progress.tsv'))]
    R = {k: load(os.path.join(a.runs, k)) for k in arms}
    C9 = {k: comp9(os.path.join(a.runs, k)) for k in arms}
    R['ctl80'] = load(a.ctl80)
    C9['ctl80'] = comp9(a.ctl80)
    common = sorted(set.intersection(*(set(v) for v in R.values())))
    P = a.at or max(p for p in common if p % WIN == 0 and p > ART)
    fb, fs = factors(a.ref, P)
    print(f'P = {P:,} ({100 * P / 501062281:.2f} %); F_bytes {fb:.3f}, F_stream {fs:.3f}; ctl80 = {a.ctl80}')
    for k in ['ctl80'] + arms:
        c = R[k][P]
        print(f'  {k:6s} out {c[0]:,} B  wall {c[2]/3600:.2f} h  user {c[3]/3600:.2f} h  sys {c[4]:.0f} s  '
              f'instr {c[5]:.4e}  cycles {c[6]:.4e}  comp9 {C9[k]}')

    def ratios(x, y):
        X, Y = R[x], R[y]
        ipre = Y[ART][5] / X[ART][5] - 1
        iart = (Y[P][5] - Y[ART][5]) / (X[P][5] - X[ART][5]) - 1
        cart = (Y[P][6] - Y[ART][6]) / (X[P][6] - X[ART][6]) - 1
        return ipre, iart, cart

    k_hi = 1.0
    if 'ctl99' in R and 'ms1_99' in R:
        _, i99, c99 = ratios('ctl99', 'ms1_99')
        k_hi = max(1.0, (1 + c99) / (1 + i99))
        print(f'same-node pair ms1_99 / ctl99: articles instr {100*i99:+.3f} %, cycles {100*c99:+.3f} %, '
              f'kappa band upper {k_hi:.3f}')
    res = {}

    def price(x, y, name, same_node):
        X, Y = R[x], R[y]
        d_pre = Y[ART][0] - X[ART][0]
        d_art = (Y[P][0] - Y[ART][0]) - (X[P][0] - X[ART][0])
        dprog = 2 * (C9[y] - C9[x]) if C9.get(x) and C9.get(y) else 0
        pa, pb = d_pre + d_art * fb, d_pre + d_art * fs
        lo, hi = min(pa, pb), max(pa, pb)
        band = sorted((lo * (1.25 if lo < 0 else 0.75), hi * (0.75 if hi < 0 else 1.25)))
        ipre, iart, cart = ratios(x, y)
        kh = max(1.0, (1 + cart) / (1 + iart)) if same_node else k_hi
        h = lambda k: ipre * T_PRE + iart * T_ART * k
        hc, hh = h(1.0), h(kh)
        dS = pa + dprog
        print(f'{name}: dB_pre {d_pre:+,}  dB_art {d_art:+,} (prefix total {d_pre + d_art:+,})  program 2x{(C9[y] or 0) - (C9[x] or 0):+,} B')
        print(f'   dS {dS/1e3:+.1f} KB [band {(band[0]+dprog)/1e3:+.1f}, {(band[1]+dprog)/1e3:+.1f}]  (F_bytes {fb:.2f};'
              f' (b) F_stream {(pb+dprog)/1e3:+.1f} KB)')
        print(f'   dinstr pre {100*ipre:+.3f} %, articles {100*iart:+.3f} %; dcycles articles '
              f'{"(same node) " if same_node else "(other node, not comparable) "}{100*cart:+.2f} %; '
              f'dh {hc:+.3f} h [kappa 1 .. {kh:.3f}: {hc:+.3f} .. {hh:+.3f}]')
        ok = dS <= -25e3 and hc <= 0.15
        print(f'   BANK (dS <= -25 KB and dh <= 0.15 h): {ok}')
        ws = [t for t in common if ART <= t <= P and (t - ART) % (2 * WIN) == 0]
        dd = [((Y[b][0] - Y[a_][0]) - (X[b][0] - X[a_][0])) for a_, b in zip(ws, ws[1:])]
        di = [100 * ((Y[b][5] - Y[a_][5]) / (X[b][5] - X[a_][5]) - 1) for a_, b in zip(ws, ws[1:])]
        print(f'   per 1 MB article window dB: {" ".join(f"{v:+d}" for v in dd)}')
        print(f'   per 1 MB article window dinstr %: {" ".join(f"{v:+.2f}" for v in di)}')
        res[name] = (dS, hc, ok)

    print()
    for x, y, same in (('ctl80', 'ms1', False), ('ctl80', 'ms3', False), ('ms1', 'ms3', True),
                       ('ctl80', 'ms4', False), ('ctl80', 'ms5', False), ('ctl80', 'ms6', False), ('ctl99', 'ms1_99', True)):
        if x in R and y in R:
            price(x, y, f'{y} vs {x}', same)
            print()


if __name__ == '__main__':
    main()
