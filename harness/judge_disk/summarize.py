#!/usr/bin/env python3
"""Slot 101: summarize replay arms ($HP_RUNS/101-judge-disk/arms/<tag>/replay.log)."""
import os, sys, re
R = sys.argv[1] if len(sys.argv) > 1 else os.path.expandvars("$HP_RUNS/101-judge-disk/arms")
def parse(path):
    rows = []
    for ln in open(path):
        if not ln.startswith(("R ", "END ")): continue
        d = {}
        for k, v in re.findall(r"(\w+)=([^\s]+)", ln):
            try: d[k] = float(v)
            except ValueError: d[k] = v
        d["tag"] = ln.split()[0]
        rows.append(d)
    return rows
arms = {}
for t in sorted(os.listdir(R)):
    p = os.path.join(R, t, "replay.log")
    if os.path.exists(p):
        rows = parse(p)
        if rows: arms[t] = rows
print(f"{'arm':14} {'pos_MB':>7} {'wall_s':>7} {'user':>7} {'sys':>6} {'volcs':>9} {'inblk_pages':>11} {'preads':>11} {'misses':>9} {'miss_us':>7} {'hit_us':>6} {'pwrites':>11} {'pool':>5} {'used':>6} {'done':>4}")
for t, rows in arms.items():
    e = rows[-1]
    mus = e["ms_miss"] * 1000 / e["misses"] if e["misses"] else 0
    hus = e["ms_hit"] * 1000 / max(1, e["preads"] - e["misses"])
    print(f"{t:14} {e['pos']/1e6:7.1f} {e['wall']:7.0f} {e['user']:7.0f} {e['sys']:6.0f} {e['volcs']:9.0f} {e['inblk']/8:11.0f} "
          f"{e['preads']:11.0f} {e['misses']:9.0f} {mus:7.1f} {hus:6.1f} {e['pwrites']:11.0f} {e['pool_mib']:5.0f} {e['used_mib']:6.0f} {'END' if e['tag']=='END' else '':>4}")
# pairwise deltas at equal position
def at(rows, pos):
    best = None
    for r in rows:
        if r["pos"] <= pos: best = r
    return best
pairs = [("j16-cand", "j16-lead"), ("cal159-cand", "cal159-lead")]
for c, l in pairs:
    if c in arms and l in arms:
        pos = min(arms[c][-1]["pos"], arms[l][-1]["pos"])
        rc, rl = at(arms[c], pos), at(arms[l], pos)
        dm = rc["misses"] - rl["misses"]
        print(f"\n{c} - {l} at {pos/1e6:.1f} MB: misses {rc['misses']:.0f} - {rl['misses']:.0f} = {dm:.0f}; "
              f"volcs {rc['volcs']-rl['volcs']:.0f}; disk pages {(rc['inblk']-rl['inblk'])/8:.0f}; preads {rc['preads']-rl['preads']:.0f}; "
              f"wall {rc['wall']-rl['wall']:.0f} s")
        for lat in (0.1, 0.3, 0.5, 1.0):
            print(f"   x {lat} ms = {dm*lat/1000/3600:.3f} h   (candidate alone: {rc['misses']*lat/1000/3600:.2f} h, leader alone: {rl['misses']*lat/1000/3600:.2f} h)")
