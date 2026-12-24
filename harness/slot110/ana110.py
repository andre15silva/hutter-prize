#!/usr/bin/env python3
"""Slot 110 gate 1: summarise bench110 timing TSVs.   python3 ana110.py <run dir>

Per (N, condition) and configuration: median over rounds of the per-round ratio shipped / candidate for mlp.up,
mlp.down and the pair (up + down).  Formats: 2-bit = best of P2d / P2L / PBS2 (up) + D2d (down);
ternary = best of P2d / P2L / PBSt (up; P2d / P2L run ternary as 2-bit codes at the same speed) + D2d.
P2Lq (lossy int8 tables) is an upper bound, not a candidate.  r_min = smallest pair ratio over the conditions.
"""
import glob
import os
import statistics as st
import sys

d = sys.argv[1]
rows = {}
for f in sorted(glob.glob(os.path.join(d, "time_*.tsv"))):
    cond = os.path.basename(f)[:-4].split("_")[2]
    for line in open(f):
        if line.startswith("#") or line.startswith("N\t") or not line.strip():
            continue
        n, pk, rd, cfg, up, dn, nz = line.rstrip("\n").split("\t")
        rows.setdefault((int(n), cond), {}).setdefault(int(rd), {})[cfg] = (float(up), float(dn), float(nz))

FMT = {"2-bit": ["P2d", "P2L", "PBS2"], "ternary": ["P2d", "P2L", "PBSt"]}
rmin = {}
for (n, cond), R in sorted(rows.items()):
    rounds = sorted(R)
    cfgs = [c for c in R[rounds[0]] if c != "P0"]
    p0u = st.median(R[r]["P0"][0] for r in rounds)
    p0d = st.median(R[r]["P0"][1] for r in rounds)
    print(f"\n## N={n} cond={cond} rounds={len(rounds)}  shipped P0: up {p0u/16:.0f} cyc/layer "
          f"({n*192/(p0u/16):.1f} weights/cyc), down {p0d/16:.0f} cyc/layer "
          f"({n*192/(p0d/16):.1f} stored weights/cyc, {R[rounds[0]]['P0'][2]:.0f} active cols)")
    print("cfg\tr_up med [min,max]\tr_down med [min,max]\tr_pair med [min,max]")
    med = {}
    for c in cfgs:
        ru = [R[r]["P0"][0] / R[r][c][0] for r in rounds]
        rd_ = [R[r]["P0"][1] / R[r][c][1] for r in rounds]
        rp = [(R[r]["P0"][0] + R[r]["P0"][1]) / (R[r][c][0] + R[r][c][1]) for r in rounds]
        med[c] = (st.median(ru), st.median(rd_), st.median(rp))
        print(f"{c}\t{st.median(ru):.3f} [{min(ru):.2f},{max(ru):.2f}]\t{st.median(rd_):.3f} [{min(rd_):.2f},{max(rd_):.2f}]"
              f"\t{st.median(rp):.3f} [{min(rp):.2f},{max(rp):.2f}]")
    for fmt, cand in FMT.items():
        best = max(cand, key=lambda c: med[c][2] if c in med else -1)
        if best not in med:
            continue
        print(f"BEST {fmt}: {best}  r_up {med[best][0]:.3f}  r_down {med[best][1]:.3f}  r_pair {med[best][2]:.3f}")
        rmin.setdefault((n, fmt), []).append((med[best][2], cond, best))
    if "P2Lq" in med:
        print(f"LOSSY bound P2Lq: r_up {med['P2Lq'][0]:.3f}  r_pair {med['P2Lq'][2]:.3f}")

print("\n## verdict input: r_min over conditions (pair ratio, best kernel per condition)")
for (n, fmt), v in sorted(rmin.items()):
    lo = min(v)
    print(f"N={n} {fmt}: r_min = {lo[0]:.3f} (cond {lo[1]}, {lo[2]}); all: " +
          ", ".join(f"{c}:{r:.3f}" for r, c, _ in v))
