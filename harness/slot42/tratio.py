#!/usr/bin/env python3
"""Slot 42: same-node time ratio of b5h vs ctl (board/log.md 2026-11-30T09:00Z pre-registration).

  tratio.py RUNS_DIR [--full-dsys-h 0.71]

RUNS_DIR holds ctlA ctlB b5hA b5hB (l1_progress.tsv v2: pos out cpu wall mono tag user sys instr cyc).
Prints per arm the counters at the last common checkpoint P, then for every (b5h_i, ctl_j) pair the ratios of
user cycles, instructions and wall time over the whole prefix and over the post-fill window [75.16 MB, P],
and the pre-registered projection 49.18 h x R_used + paging."""
import argparse
import os

WIN = 501070
POST = 150 * WIN          # 75,160,500
N = 501062281


def load(d):
    cp = {}
    for l in open(os.path.join(d, 'l1_progress.tsv')):
        if l[0] == '#':
            continue
        f = l.rstrip('\n').split('\t')
        cp[int(f[0])] = dict(cpu=float(f[2]), wall=float(f[3]), user=float(f[6]), sys=float(f[7]),
                             ins=int(f[8]), cyc=int(f[9]))
    return cp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs')
    ap.add_argument('--full-dsys-h', type=float, default=(5445 - 2904) / 3600)
    a = ap.parse_args()
    R = {k: load(os.path.join(a.runs, k)) for k in ('ctlA', 'ctlB', 'b5hA', 'b5hB')
         if os.path.exists(os.path.join(a.runs, k, 'l1_progress.tsv'))}
    P = max(set.intersection(*(set(v) for v in R.values())))
    print(f'P = {P:,} ({100 * P / N:.2f} %), post-fill window from {POST:,}')
    for k, v in R.items():
        c = v[P]
        print(f'  {k}: user {c["user"]/3600:.2f} h  sys {c["sys"]:.0f} s  wall {c["wall"]/3600:.2f} h  '
              f'cyc {c["cyc"]:.4e}  ins {c["ins"]:.4e}  CPI {c["cyc"]/c["ins"]:.3f}  '
              f'post-fill CPI {(c["cyc"]-v[POST]["cyc"])/(c["ins"]-v[POST]["ins"]):.3f}')
    rw, rp, iw, ww, ds = [], [], [], [], []
    for b in ('b5hA', 'b5hB'):
        for c in ('ctlA', 'ctlB'):
            if b not in R or c not in R:
                continue
            B, C = R[b], R[c]
            r_whole = B[P]['cyc'] / C[P]['cyc']
            r_post = (B[P]['cyc'] - B[POST]['cyc']) / (C[P]['cyc'] - C[POST]['cyc'])
            i_whole = B[P]['ins'] / C[P]['ins']
            w_whole = B[P]['wall'] / C[P]['wall']
            d_sys_post = (B[P]['sys'] - B[POST]['sys']) - (C[P]['sys'] - C[POST]['sys'])
            rw.append(r_whole); rp.append(r_post); iw.append(i_whole); ww.append(w_whole)
            ds.append(B[P]['sys'] - C[P]['sys'] + d_sys_post / (P - POST) * (N - P))
            print(f'  {b}/{c}: cycles whole {r_whole:.4f}  post-fill {r_post:.4f}  instructions {i_whole:.4f}  '
                  f'wall {w_whole:.4f}  dsys {B[P]["sys"]-C[P]["sys"]:+.0f} s')
    m = lambda x: sum(x) / len(x)
    print(f'mean R_whole {m(rw):.4f} [{min(rw):.4f}, {max(rw):.4f}]   mean R_post {m(rp):.4f} '
          f'[{min(rp):.4f}, {max(rp):.4f}]   instructions {m(iw):.4f}   wall {m(ww):.4f} [{min(ww):.4f}, {max(ww):.4f}]')
    paging = max(a.full_dsys_h, m(ds) / 3600)
    Ru = max(m(rw), m(rp))
    proj = 49.18 * Ru + paging
    lo = 49.18 * max(min(rw), min(rp)) + paging
    hi = 49.18 * max(max(rw), max(rp)) + paging
    cls = lambda t: 'PASS' if t <= 53.5 else ('MARGINAL' if t <= 54.5 else 'FAIL')
    print(f'paging: full-run measured {a.full_dsys_h:.2f} h, this job extrapolated {m(ds)/3600:.2f} h -> {paging:.2f} h')
    print(f'projected reference time = 49.18 x {Ru:.4f} + {paging:.2f} = {proj:.2f} h  (spread {lo:.2f} .. {hi:.2f})'
          f'  -> {cls(proj)} [{cls(hi)} at the top of the spread]')


if __name__ == '__main__':
    main()
