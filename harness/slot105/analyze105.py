#!/usr/bin/env python3
"""Slot 105: pre-registered pricing of the hour buyers (board/slots/105-hour-price.md).

  analyze105.py RUNS_DIR [--at BYTES] [--ref stream_rate.tsv] [--ref88 DIR]

RUNS_DIR holds ctl/ W/ T8/ T10/ (l1_progress.tsv v2).  For every arm vs ctl (and T10 vs T8) it prints the
projected full-stream byte change, the reference hours it adds and the KB/h rate, as pre-registered:
  dS  = dpre + dart * F_bytes (central, (a)); band 0.75*min .. 1.25*max of (a), (b); + 2 * dcomp9
  dh  = dIpre/Ipre * 1.07 h + dIart/Iart * 49.49 h * kappa
  W calibrated by slot 42's #1a|b5 (bytes x1.367, article instructions x1.239) at 6 %.
Only the standard library is used."""
import argparse
import os

WIN = 501070
ART = 38 * WIN          # 19,040,660
T_PRE, T_ART = 1.07, 49.49
CAL_W = (1.367, 1.239)  # slot 42 #1a|b5: 29.9 % result / 6 % projection (bytes, article instructions)
KAPPA = {'W': (1.145, 1.0, 1.29)}


def load(d):
    cp = {}
    for l in open(os.path.join(d, 'l1_progress.tsv')):
        if l[0] == '#':
            continue
        f = l.rstrip('\n').split('\t')
        cp[int(f[0])] = (int(f[1]), float(f[2]), float(f[3]), float(f[6]), float(f[7]), int(f[8]), int(f[9]))
    return cp


def comp9(d):
    for l in open(os.path.join(d, 'result.env')):
        if l.startswith('comp9_bytes='):
            v = l.split('=', 1)[1].strip()
            return int(v) if v else None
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
    ap.add_argument('--ref88', default=os.path.join(os.environ.get('HP_RUNS', ''), '88-xover/j1/B1'))
    a = ap.parse_args()
    arms = [k for k in ['ctl', 'W', 'T8', 'T10'] if os.path.exists(os.path.join(a.runs, k, 'l1_progress.tsv'))]
    R = {k: load(os.path.join(a.runs, k)) for k in arms}
    C9 = {k: comp9(os.path.join(a.runs, k)) for k in arms}
    common = sorted(set.intersection(*(set(v) for v in R.values())))
    P = a.at or max(p for p in common if p % WIN == 0)
    fb, fs = factors(a.ref, P)
    print(f'P = {P:,} ({100 * P / 501062281:.2f} %); F_bytes {fb:.3f}, F_stream {fs:.3f}')
    # control check against slot 88's runs of the same binary
    r88 = load(a.ref88)
    ticks = [t for t in R['ctl'] if t in r88]
    bad = [t for t in ticks if R['ctl'][t][0] != r88[t][0]]
    ib = max(abs(R['ctl'][t][5] / r88[t][5] - 1) for t in ticks if t > 0)
    print(f'ctl vs slot 88 {a.ref88}: {len(ticks)} common ticks, byte mismatches {len(bad)}, '
          f'max instr deviation {100 * ib:.4f} %')
    for k in arms:
        c = R[k][P]
        print(f'  {k:4s} out {c[0]:,} B  wall {c[2]/3600:.2f} h  user {c[3]/3600:.2f} h  sys {c[4]:.0f} s  '
              f'instr {c[5]:.4e}  cycles {c[6]:.4e}  comp9 {C9[k]}')

    def price(x, y, name):
        X, Y = R[x], R[y]
        d_pre = Y[ART][0] - X[ART][0]
        d_art = (Y[P][0] - Y[ART][0]) - (X[P][0] - X[ART][0])
        dprog = 2 * (C9[y] - C9[x]) if C9.get(x) and C9.get(y) else 0
        pa, pb = d_pre + d_art * fb, d_pre + d_art * fs
        lo, hi = min(pa, pb), max(pa, pb)
        band = sorted((lo * (1.25 if lo < 0 else 0.75), hi * (0.75 if hi < 0 else 1.25)))
        ipre = Y[ART][5] / X[ART][5] - 1
        iart = (Y[P][5] - Y[ART][5]) / (X[P][5] - X[ART][5]) - 1
        cart = (Y[P][6] - Y[ART][6]) / (X[P][6] - X[ART][6]) - 1
        kc, kl, kh = KAPPA.get(name, (1.0, 1.0, max(1.0, (1 + cart) / (1 + iart))))
        out = []
        for lab, cb, ci in ([('raw', 1.0, 1.0)] + ([('calibrated', *CAL_W)] if name == 'W' else [])):
            dS = d_pre + (pa - d_pre) * cb + dprog
            dSb = (band[0] * cb + dprog, band[1] * cb + dprog)
            h = lambda k: ipre * T_PRE + iart * ci * T_ART * k
            hc, hl, hh = h(kc), h(kl), h(kh)
            rate = -dS / 1e3 / hc if hc else float('nan')
            print(f'{name:6s} [{lab}] dB_pre {d_pre:+,}  dB_art {d_art:+,}  program {dprog:+,} B  '
                  f'dS {dS/1e3:+.1f} KB [{dSb[0]/1e3:+.1f}, {dSb[1]/1e3:+.1f}]')
            print(f'{"":6s}  dinstr pre {100*ipre:+.3f} %, articles {100*iart*ci:+.3f} %;  dcycles articles '
                  f'(same node) {100*cart:+.2f} %;  kappa {kc:.3f} [{kl:.3f}, {kh:.3f}];  dh {hc:+.2f} h '
                  f'[{min(hl, hh):+.2f}, {max(hl, hh):+.2f}]')
            rs = [-x / 1e3 / y for x in dSb for y in (hl, hh) if y]
            print(f'{"":6s}  RATE {rate:.1f} KB/h  (band {min(rs):.1f} .. {max(rs):.1f});  '
                  f'pass(>=25 KB/h and >=1 h): {rate >= 25 and hc >= 1.0}')
            out.append((lab, dS, hc, rate))
        # stability: per ~1 MB window (2 ticks of 501,070) article byte delta
        ws = [t for t in common if t >= ART and t <= P and (t - ART) % (2 * WIN) == 0]
        dd = [((Y[b][0] - Y[a_][0]) - (X[b][0] - X[a_][0])) for a_, b in zip(ws, ws[1:])]
        di = [100 * ((Y[b][5] - Y[a_][5]) / (X[b][5] - X[a_][5]) - 1) for a_, b in zip(ws, ws[1:])]
        print(f'{"":6s}  per 1 MB window dB: {" ".join(f"{v:+d}" for v in dd)}')
        print(f'{"":6s}  per 1 MB window dinstr %: {" ".join(f"{v:+.2f}" for v in di)}')
        return out

    print()
    for k in arms[1:]:
        price('ctl', k, k)
        print()
    if 'T8' in R and 'T10' in R:
        print('-- increment tau 8 -> 10')
        price('T8', 'T10', 'T8->10')


if __name__ == '__main__':
    main()
