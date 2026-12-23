#!/usr/bin/env python3
"""Slot 108: pre-registered read-out of the skip-path floor twins (board/slots/108-skip-floor.md).

  analyze108.py RUNS_DIR [--at BYTES] [--ref stream_rate.tsv] [--ref88 DIR ...]

RUNS_DIR holds ctl/ F/ (l1_progress.tsv v2).  Prints: ctl vs slot 88 (byte identity at common ticks), the decisive
delta at P (last common tick or --at), the prefix-scaled threshold theta = 1000 B * out_ctl(P) / 89.19e6, the verdict,
and (not decisive) the full-stream projection dS = dpre + dart * F_bytes (band with F_stream, as slot 105), per-1-MB
article window deltas and the instruction delta.  Standard library only."""
import argparse
import os

WIN = 501070
ART = 38 * WIN          # 19,040,660
FULL_CODED = 89.19e6


def load(d):
    cp = {}
    for l in open(os.path.join(d, 'l1_progress.tsv')):
        if l[0] == '#':
            continue
        f = l.rstrip('\n').split('\t')
        cp[int(f[0])] = (int(f[1]), float(f[2]), float(f[3]), float(f[6]), float(f[7]), int(f[8]), int(f[9]))
    return cp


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
    ap.add_argument('--ref88', nargs='*', default=[os.path.join(os.environ.get('HP_RUNS', ''), f'88-xover/{j}/{b}')
                                                   for j in ('j1', 'j2', 'j3', 'j4') for b in ('B1', 'B2')])
    a = ap.parse_args()
    X, Y = load(os.path.join(a.runs, 'ctl')), load(os.path.join(a.runs, 'F'))
    common = sorted(set(X) & set(Y))
    P = a.at or common[-1]
    print(f'P = {P:,} ({100 * P / 501062281:.2f} % of the coder stream); common ticks {len(common)}')
    for r in a.ref88:
        if not os.path.exists(os.path.join(r, 'l1_progress.tsv')):
            continue
        R = load(r)
        t = [k for k in X if k in R]
        bad = [k for k in t if X[k][0] != R[k][0]]
        ib = max(abs(X[k][5] / R[k][5] - 1) for k in t if k > 0)
        print(f'  ctl vs {r}: {len(t)} common ticks, byte mismatches {len(bad)}, max instr deviation {100 * ib:.4f} %')
    for k, R in (('ctl', X), ('F', Y)):
        c = R[P]
        print(f'  {k:4s} out {c[0]:,} B  wall {c[2]/3600:.2f} h  user {c[3]/3600:.2f} h  instr {c[5]:.5e}  cycles {c[6]:.5e}')
    d = Y[P][0] - X[P][0]
    theta = 1000.0 * X[P][0] / FULL_CODED
    verdict = 'PASS' if d <= -theta else ('KILL' if d >= 0 else 'between (not a pass)')
    print(f'DELTA at P: {d:+,} B   theta {theta:.1f} B   verdict {verdict}')
    di = Y[P][5] / X[P][5] - 1
    print(f'instructions at P: {100 * di:+.4f} %   cycles (same node) {100 * (Y[P][6] / X[P][6] - 1):+.3f} %')
    if P > ART and ART in X and ART in Y:
        fb, fs = factors(a.ref, P)
        d_pre = Y[ART][0] - X[ART][0]
        d_art = d - d_pre
        pa, pb = d_pre + d_art * fb, d_pre + d_art * fs
        lo, hi = min(pa, pb), max(pa, pb)
        band = sorted((lo * (1.25 if lo < 0 else 0.75), hi * (0.75 if hi < 0 else 1.25)))
        print(f'pre-article dB {d_pre:+,}  article dB {d_art:+,}  F_bytes {fb:.3f}  F_stream {fs:.3f}')
        print(f'projection (pass-through 1.0): dS {pa/1e3:+.2f} KB  band [{band[0]/1e3:+.2f}, {band[1]/1e3:+.2f}] KB')
        iart = (Y[P][5] - Y[ART][5]) / (X[P][5] - X[ART][5]) - 1
        ipre = Y[ART][5] / X[ART][5] - 1
        print(f'instructions: pre {100 * ipre:+.4f} %  articles {100 * iart:+.4f} %')
        ws = [t for t in common if t >= ART and t <= P and (t - ART) % (2 * WIN) == 0]
        dd = [((Y[b][0] - Y[a_][0]) - (X[b][0] - X[a_][0])) for a_, b in zip(ws, ws[1:])]
        print(f'per 1 MB article window dB: {" ".join(f"{v:+d}" for v in dd)}')
    ps = [t for t in common if t <= min(P, ART) and t % (4 * WIN) == 0]
    print('pre-article cumulative dB every 2 MB: ' + ' '.join(f'{t/1e6:.0f}:{Y[t][0]-X[t][0]:+d}' for t in ps))


if __name__ == '__main__':
    main()
