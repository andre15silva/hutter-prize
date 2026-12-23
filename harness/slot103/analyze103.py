#!/usr/bin/env python3
"""Slot 103: read the L1 runs of the row-cap job and apply the pre-registered kill line.

  python3 -I analyze103.py <run dir with ctl/ a/ ap/> [reference l1_progress.tsv]

Prints: control vs reference checkpoint equality; the counter table of the control (pooled share of
non-skipped bits per mixer and zone); arm deltas per zone and on the 18.93-25.05 MB slice; K1/K2.
"""
import os
import sys

R = sys.argv[1]
REF = sys.argv[2] if len(sys.argv) > 2 else None
ARMS = ["ctl", "a", "ap"]
SLICE_LO = 18_930_000


def prog(path):
    d = {}
    for ln in open(path):
        if ln.startswith("#"):
            continue
        f = ln.rstrip("\n").split("\t")
        if f[5] in ("c", "s"):
            d[int(f[0])] = (int(f[1]), float(f[2]), int(f[8]), int(f[9]))
    return d


def counters(path):
    """the dump with the largest pos (embedded blocks run in other processes)"""
    blocks = []
    for ln in open(path, errors="replace"):
        if ln.startswith("#hp103 arm="):
            blocks.append((dict(kv.split("=") for kv in ln.split()[1:]), []))
        elif ln.startswith("hp103\t") and blocks:
            blocks[-1][1].append([int(x) for x in ln.split("\t")[1:]])
    if not blocks:
        return {}, []
    return max(blocks, key=lambda b: int(b[0]["pos"]))


P = {a: prog(os.path.join(R, a, "l1_progress.tsv")) for a in ARMS if os.path.exists(os.path.join(R, a, "l1_progress.tsv"))}
C = {a: counters(os.path.join(R, a, "stderr.log")) for a in P}
if os.environ.get("COUNTERS"):   # control counters from another run of the same binary
    C["ctl"] = counters(os.environ["COUNTERS"])

if REF:
    ref = prog(REF)
    common = sorted(set(ref) & set(P["ctl"]))
    diff = [p for p in common if ref[p][0] != P["ctl"][p][0]]
    print(f"control vs reference: {len(common)} common checkpoints, {len(diff)} differ"
          + (f" (first at {diff[0]})" if diff else ""))

head, rows = C["ctl"]
print("control counters:", head)
zs = [int(x) for x in head["zone_start"].split(",")]
stop = int(head["pos"])
names = ["metadata", "text start", "articles <18.93", "articles >=18.93"]
bounds = zs[:4] + [stop]
print("zones (stream bytes):", ", ".join(f"{names[i]} {bounds[i]:,}-{bounds[i+1]:,}" for i in range(4)))
print("\nmixer inputs | non-skipped bits by zone | pooled share by zone | pooled share, articles | map size end of zone | cap hit at")
art_share = {}
for m in sorted({r[0] for r in rows}):
    rr = {r[2]: r for r in rows if r[0] == m}
    pr = [rr[z][3] for z in range(4)]
    po = [rr[z][4] for z in range(4)]
    me = [rr[z][6] for z in range(4)]
    sh = [po[z] / pr[z] if pr[z] else 0 for z in range(4)]
    art = (po[2] + po[3]) / max(1, pr[2] + pr[3])
    art_share[m] = art
    print(f"{m:3d} {rr[0][1]:4d} | " + " ".join(f"{x:10,d}" for x in pr) + " | "
          + " ".join(f"{x:6.3f}" for x in sh) + f" | {art:6.3f} | " + " ".join(f"{x:6d}" for x in me)
          + f" | {rr[0][7]:,}")
l0 = {m: s for m, s in art_share.items() if m < 24}
k1_pass = any(s >= 0.10 for s in l0.values())
print(f"\nK1: layer-0 mixers with pooled article share >= 10 %: "
      f"{sorted(m for m, s in l0.items() if s >= 0.10)} -> {'holds (go on)' if k1_pass else 'KILL'}")


def at(d, pos):
    """out_bytes at the last checkpoint <= pos (and its offset)."""
    ks = [p for p in d if p <= pos]
    if not ks:
        return 0, 0
    p = max(ks)
    return p, d[p][0]


ends = sorted(P["ctl"])
last = min(max(P[a]) for a in P)
lo_p = min(p for p in P["ctl"] if p >= SLICE_LO)
print(f"\nslice: checkpoint {lo_p:,} to {last:,}")
zb = [0] + [max(p for p in P['ctl'] if p <= b) for b in zs[1:4]] + [last]
for a in P:
    if a == "ctl":
        continue
    out = []
    for i in range(4):
        b0, b1 = zb[i], zb[i + 1]
        dc = (P["ctl"][b1][0] if b1 else 0) - (P["ctl"][b0][0] if b0 else 0)
        da = (P[a][b1][0] if b1 else 0) - (P[a][b0][0] if b0 else 0)
        out.append((names[i], b0, b1, dc, da - dc))
    print(f"\narm {a}:")
    for n, b0, b1, dc, dd in out:
        print(f"  {n:18s} {b0:>12,}-{b1:<12,} control {dc:10,d} B  delta {dd:+8,d} B ({100*dd/max(1,dc):+.4f} %)")
    sc = P["ctl"][last][0] - P["ctl"][lo_p][0]
    sa = P[a][last][0] - P[a][lo_p][0]
    d = sa - sc
    print(f"  slice 18.93-25.05  control {sc:,} B, delta {d:+,} B ({100*d/sc:+.4f} %); K2 needs <= {-0.0002*sc:.0f} B "
          f"-> {'holds' if d <= -0.0002 * sc else 'KILL'}")
    # S-equivalent (slot 36 form): delta metadata + delta text start + delta articles per MB x 482 MB
    art_mb = (last - zb[2]) / 1e6
    dart = out[2][4] + out[3][4]
    s_eq = out[0][4] + out[1][4] + dart / art_mb * 482
    print(f"  S-equivalent (pass-through 1.0): {out[0][4]:+,} + {out[1][4]:+,} + {dart:+,} B/{art_mb:.2f} MB x 482 MB "
          f"= {s_eq/1000:+.1f} KB")
    ic, ia = P["ctl"][last][2], P[a][last][2]
    cc, ca = P["ctl"][last][3], P[a][last][3]
    ic0, ia0 = P["ctl"][zb[2]][2], P[a][zb[2]][2]
    cc0, ca0 = P["ctl"][zb[2]][3], P[a][zb[2]][3]
    print(f"  articles: instructions {100*((ia-ia0)/(ic-ic0)-1):+.2f} %, cycles {100*((ca-ca0)/(cc-cc0)-1):+.2f} % vs control"
          f" (same job, other core)")
    hh, rr = C[a]
    if rr:
        print("  counters:", hh)
        for m in sorted({r[0] for r in rr if r[0] < 24}):
            z = {r[2]: r for r in rr if r[0] == m}
            pr = z[2][3] + z[3][3]
            po = z[2][4] + z[3][4]
            print(f"    mixer {m:2d} flushed {z[0][9]} articles pooled {po/max(1,pr):.3f} map end {z[3][6]} recap at {z[0][8]:,}")
