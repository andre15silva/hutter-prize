#!/usr/bin/env python3
"""Slot 42: pre-registered conversion of the L1 arms (board/log.md, 2026-11-24T14:10Z).

  analyze42.py RUNS_DIR [--at BYTES] [--ref stream_rate.tsv] [--comp9 ARM=BYTES ...]

RUNS_DIR holds ctl/ b5/ b5w/ b5wl/ (l1_progress.tsv v2, result.env, rss.txt).  For every arm vs the
control and for every change as the difference of consecutive arms (#5 = b5-ctl, #1a = b5w-b5,
#2 = b5wl-b5w) it prints:
  dB_pre   coded bytes to the article start (window 38, 19,040,660)
  dB_art   coded bytes over 19.04 MB .. P
  dB_late  coded bytes over 100.214 MB .. P (last third)
  (a) dB_pre + dB_art * F_bytes, (b) * F_stream, (c) dB_pre + dB_art + dB_late * F_late
  central = mean(a, c); band = 0.75*min .. 1.25*max (signed: toward and away from zero)
  + 2 * dcomp9 (release builds, --comp9)
  dins%    user instructions over the articles (exact), whole prefix too
  dsys_s   system seconds at P and over the last third; d(wall-cpu)
  peak RSS (rss.txt)
Only the standard library is used."""
import argparse
import os

WIN = 501070
ART = 38 * WIN          # 19,040,660
LATE = 200 * WIN        # 100,214,000
ARMS = ['ctl', 'b5', 'b5w', 'b5wl', 'b5h', 'b5wh']
CHANGES = [('#5', 'ctl', 'b5'), ('#1a', 'b5', 'b5w'), ('#2', 'b5w', 'b5wl'), ('#2h|b5', 'b5', 'b5h'),
           ('#2h|b5w', 'b5w', 'b5wh')]


def load(d):
    cp = {}
    for l in open(os.path.join(d, 'l1_progress.tsv')):
        if l[0] == '#':
            continue
        f = l.rstrip('\n').split('\t')
        # pos: out, cpu, wall, user, sys, instr, cyc
        cp[int(f[0])] = (int(f[1]), float(f[2]), float(f[3]), float(f[6]), float(f[7]), int(f[8]), int(f[9]))
    return cp


def peak_rss(d):
    try:
        return int(open(os.path.join(d, 'rss.txt')).read().split()[1])
    except Exception:
        return None


def factors(ref, P):
    rows = [l.split('\t') for l in open(ref) if l[0].isdigit()]
    out = [int(r[2]) for r in rows]
    end = int(rows[-1][1])
    a, p, la = ART // WIN, P // WIN, LATE // WIN
    fb = sum(out[a:]) / sum(out[a:p])
    fs = (end - ART) / (P - ART)
    fl = sum(out[p:]) / sum(out[la:p]) if p > la else float("nan")
    return fb, fs, fl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs')
    ap.add_argument('--at', type=int)
    ap.add_argument('--ref', default=os.path.join(os.environ.get('HP_RUNS', ''), '02-report/stream_rate.tsv'))
    ap.add_argument('--comp9', nargs='*', default=[])
    ap.add_argument('--arms', help='comma list of arms to use (default: all present)')
    a = ap.parse_args()
    R = {k: load(os.path.join(a.runs, k)) for k in ARMS if os.path.exists(os.path.join(a.runs, k, 'l1_progress.tsv'))}
    if a.arms:
        R = {k: v for k, v in R.items() if k in a.arms.split(',')}
    common = sorted(set.intersection(*(set(v) for v in R.values())))
    P = a.at or max(p for p in common if p % WIN == 0)
    fb, fs, fl = factors(a.ref, P)
    comp = {k: int(v) for k, v in (x.split('=') for x in a.comp9)}
    print(f'P = {P:,} ({100 * P / 501062281:.2f} %); F_bytes {fb:.3f}, F_stream {fs:.3f}, F_late {fl:.3f}'
          f' (late window from {LATE:,})')
    ok_late = P > LATE
    for k in R:
        c = R[k][P]
        print(f'  {k:5s} out {c[0]:,} B  cpu {c[1]/3600:.2f} h  wall {c[2]/3600:.2f} h  user {c[3]/3600:.2f} h'
              f'  sys {c[4]:.0f} s  instr {c[5]:.4e}  peak RSS {peak_rss(os.path.join(a.runs, k))} kB')

    def diff(x, y):
        X, Y = R[x], R[y]
        d_pre = Y[ART][0] - X[ART][0]
        d_art = (Y[P][0] - Y[ART][0]) - (X[P][0] - X[ART][0])
        d_late = ((Y[P][0] - Y[LATE][0]) - (X[P][0] - X[LATE][0])) if ok_late else 0
        pa = d_pre + d_art * fb
        pb = d_pre + d_art * fs
        pc = d_pre + d_art + d_late * fl if ok_late else pa
        cen = (pa + pc) / 2
        lo, hi = min(pa, pb, pc), max(pa, pb, pc)
        band = sorted((lo * (1.25 if lo < 0 else 0.75), hi * (0.75 if hi < 0 else 1.25)))
        dprog = 2 * (comp[y] - comp[x]) if x in comp and y in comp else 0
        ia = (Y[P][5] - Y[ART][5]) / (X[P][5] - X[ART][5]) - 1
        iw = Y[P][5] / X[P][5] - 1
        il = (Y[P][5] - Y[LATE][5]) / (X[P][5] - X[LATE][5]) - 1 if ok_late else float('nan')
        cy = (Y[P][6] - Y[ART][6]) / (X[P][6] - X[ART][6]) - 1
        dsys = Y[P][4] - X[P][4]
        dsys_l = (Y[P][4] - Y[LATE][4]) - (X[P][4] - X[LATE][4]) if ok_late else float('nan')
        dwc = (Y[P][2] - Y[P][1]) - (X[P][2] - X[P][1])
        return dict(d_pre=d_pre, d_art=d_art, d_late=d_late, pa=pa, pb=pb, pc=pc, cen=cen + dprog,
                    band=(band[0] + dprog, band[1] + dprog), dprog=dprog, ia=ia, iw=iw, il=il, cy=cy,
                    dsys=dsys, dsys_l=dsys_l, dwc=dwc)

    def show(name, x, y):
        if x not in R or y not in R:
            return
        d = diff(x, y)
        print(f'{name:10s} dB_pre {d["d_pre"]:+,}  dB_art {d["d_art"]:+,}  dB_late {d["d_late"]:+,}')
        print(f'{"":10s} (a) {d["pa"]/1e3:+.1f}  (b) {d["pb"]/1e3:+.1f}  (c) {d["pc"]/1e3:+.1f} KB;'
              f' program {d["dprog"]:+,} B;  central {d["cen"]/1e3:+.1f} KB, band {d["band"][0]/1e3:+.1f} .. '
              f'{d["band"][1]/1e3:+.1f} KB')
        print(f'{"":10s} dinstr articles {100*d["ia"]:+.3f} %, whole {100*d["iw"]:+.3f} %, last third '
              f'{100*d["il"]:+.3f} %;  dcyc articles {100*d["cy"]:+.2f} %;  dsys {d["dsys"]:+.0f} s '
              f'(last third {d["dsys_l"]:+.0f} s);  d(wall-cpu) {d["dwc"]:+.0f} s')

    print('\n-- arms vs control')
    for k in ARMS[1:]:
        show(k, 'ctl', k)
    print('\n-- changes (consecutive arms)')
    for n, x, y in CHANGES:
        show(n, x, y)


if __name__ == '__main__':
    main()
