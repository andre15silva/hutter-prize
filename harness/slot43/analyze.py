#!/usr/bin/env python3
"""Slot 43: proxy deltas of replay arms, calibration against real L1 deltas, full-stream conversion.

  analyze.py <arms dir> [control name]

Each arm is <arms dir>/<name>.tsv (replay output).  Real L1 runs for the calibration arms are read from
$HP_RUNS (slots 02, 06, 16; neif 2.0 container, same coder stream).  All numbers in bytes of coded output.
"""
import os, sys, math, glob

RUNS = os.environ.get("HP_RUNS", "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs")
WIN = 501070
CTL_REAL = f"{RUNS}/16-sem20/16-ctl/l1_progress.tsv"
# calibration arm -> (real run, window start %, window end %)
CAL = {
    "cal_nosem": (f"{RUNS}/02-abl10-sem/02-nosem/l1_progress.tsv", 3.8, 9.9),
    "cal_q95": (f"{RUNS}/02-abl10-sem/02-semq95/l1_progress.tsv", 3.8, 9.9),
    "cal_semdeep": (f"{RUNS}/06-r10-semd/06-semdeep/l1_progress.tsv", 3.8, 9.9),
    "cal_sp900": (f"{RUNS}/06-r20-semsp/06-semsp900/l1_progress.tsv", 9.9, 19.9),
    "cal_sp850": (f"{RUNS}/06-r20-semsp/06-semsp850/l1_progress.tsv", 9.9, 19.9),
    "cal_idx2": (f"{RUNS}/16-sem20/16-idx2/l1_progress.tsv", 9.9, 19.9),
    "cal_ring2": (f"{RUNS}/16-sem20/16-ring2/l1_progress.tsv", 9.9, 19.9),
    "cal_ringh": (f"{RUNS}/16-sem20/16-ringh/l1_progress.tsv", 9.9, 19.9),
}


def cp(pct):
    return int(round(pct * 10)) * WIN


def real_out(path):
    d = {}
    for line in open(path):
        if line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) > 5 and f[5] in ("c", "s"):
            d[int(f[0])] = int(f[1])
    return d


def load(path):
    rows = {}
    for i, line in enumerate(open(path)):
        if i == 0:
            continue
        f = line.split("\t")
        rows[int(f[0])] = [float(x) for x in f[2:8]]   # n nnb tf_base tf_mix fin_base fin_mix
    return rows


def wsum(rows, a, b, col):
    i0, i1 = int(round(a * 10)), int(round(b * 10))
    return sum(rows[i][col] for i in range(i0, i1) if i in rows)


def main():
    d = sys.argv[1]
    ctl = sys.argv[2] if len(sys.argv) > 2 else "ctl"
    arms = {os.path.basename(p)[:-4]: load(p) for p in sorted(glob.glob(f"{d}/*.tsv"))}
    if ctl not in arms:
        sys.exit(f"no control {ctl}")
    C = arms[ctl]
    ctl_real = real_out(CTL_REAL)
    print("# calibration: proxy delta (bytes, arm - control) vs real L1 delta (neif 2.0 runs)")
    print("arm\twindow\tP-tf\tP-fin\treal\treal/P-tf\treal/P-fin")
    pts = []
    for name, (path, a, b) in CAL.items():
        if name not in arms or not os.path.exists(path):
            continue
        R = arms[name]
        dtf = (wsum(R, a, b, 3) - wsum(C, a, b, 3)) / 8
        dfi = (wsum(R, a, b, 5) - wsum(C, a, b, 5)) / 8
        ro = real_out(path)
        real = (ro[cp(b)] - ro[cp(a)]) - (ctl_real[cp(b)] - ctl_real[cp(a)])
        pts.append((name, dtf, dfi, real))
        rt = real / dtf if dtf else float("nan")
        rf = real / dfi if dfi else float("nan")
        print(f"{name}\t{a}-{b}\t{dtf:+.0f}\t{dfi:+.0f}\t{real:+d}\t{rt:.3f}\t{rf:.3f}")
    # slope through the origin, without the whole-cache ablation (marginal changes only) and with it
    for lab, sel in (("marginal", [p for p in pts if p[0] != "cal_nosem"]), ("all", pts)):
        if not sel:
            continue
        st = sum(p[1] * p[3] for p in sel) / max(1e-9, sum(p[1] ** 2 for p in sel))
        sf = sum(p[2] * p[3] for p in sel) / max(1e-9, sum(p[2] ** 2 for p in sel))
        print(f"# slope real/P-tf ({lab}) = {st:.3f}; real/P-fin ({lab}) = {sf:.3f}")
    print()
    print("# arms vs control, window 9.9-19.9 % (primary) and 3.8-9.9 %; bytes of the proxy")
    print("arm\tlookups9.9-19.9\tP-tf\tP-fin\tP-tf(3.8-9.9)\tP-fin(3.8-9.9)\tP-tf base check")
    for name, R in arms.items():
        dtf = (wsum(R, 9.9, 19.9, 3) - wsum(C, 9.9, 19.9, 3)) / 8
        dfi = (wsum(R, 9.9, 19.9, 5) - wsum(C, 9.9, 19.9, 5)) / 8
        dtf2 = (wsum(R, 3.8, 9.9, 3) - wsum(C, 3.8, 9.9, 3)) / 8
        dfi2 = (wsum(R, 3.8, 9.9, 5) - wsum(C, 3.8, 9.9, 5)) / 8
        bc = (wsum(R, 9.9, 19.9, 2) - wsum(C, 9.9, 19.9, 2)) / 8
        print(f"{name}\t{wsum(R, 9.9, 19.9, 0):.0f}\t{dtf:+.0f}\t{dfi:+.0f}\t{dtf2:+.0f}\t{dfi2:+.0f}\t{bc:+.0f}")


if __name__ == "__main__":
    main()
