#!/usr/bin/env python3
"""Slot 45 M1: loss map of the coder by content class and by predictor.

lossmap.py OUT.json CLS STREAM SEITEN label=DUMP[:from:to] ...
  CLS     classify.c output (one byte per stream byte: primary class << 4 | token type)
  DUMP    L1 per-byte dump (24-B records: u32 pos, u8 byte, u8 flags, u8 mbyte, u8 mlen, f32 fin, tf, fx, pp bits)
For every dump and every range (stream offsets) the sums of final / tf / fxcm / PPMd bits and counts are
accumulated by (zone, primary class, token type), plus: bytes where final < tf, bits where final < tf, and which
single expert (tf / fxcm / PPMd) is cheapest on the true byte. The stream byte of every record is checked against
STREAM (the rebuilt coder stream).
"""
import json
import sys

import numpy as np

DT = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
PRIM = ["meta", "textstart", "redirect", "pagehead", "unicode", "interlang", "table", "template", "link", "number",
        "rareword", "markup", "prose"]
TOK = ["code", "letter", "digit", "uni", "space", "case", "markup", "punct", "ctrl"]
ZONES = ["metadata", "textstart", "redirects", "articles1", "calendar", "articles2", "census", "image", "wikipedia",
         "disambig"]
ZPAGE = [0, 71148, 143227, 146644, 184166, 220685, 234593, 235500, 243425]   # first page of redirects..disambig, end
RANGES = [("0-13.0", 0, 13_023_920), ("13.0-18.9", 13_023_920, 18_930_000), ("18.9-49.6", 18_930_000, 49_605_930),
          ("49.6-75.2", 49_605_930, 75_160_500), ("75.2-149.8", 75_160_500, 149_819_930)]
CH = 5_000_000


def zone_bounds(seiten):
    anc = []
    for ln in open(seiten).read().split("\n")[1:]:
        if not ln:
            continue
        f = ln.split("\t")
        a = int(f[1])
        anc.append(a if a >= 0 else int(f[2]))
    b = [0, 13_023_920]
    for p in ZPAGE:
        b.append(anc[p] if p < len(anc) else 10**12)
    return np.array(b[:-1] + [10**12], dtype=np.int64)   # zone z = [b[z], b[z+1])


def main():
    out, clsf, streamf, seiten = sys.argv[1:5]
    cls = np.memmap(clsf, np.uint8, mode="r")
    stream = np.memmap(streamf, np.uint8, mode="r")
    zb = zone_bounds(seiten)
    res = {"zone_bounds": zb.tolist(), "prim": PRIM, "tok": TOK, "zones": ZONES, "dumps": {}}
    nz, npm, nt = len(ZONES), len(PRIM), len(TOK)
    for arg in sys.argv[5:]:
        label, spec = arg.split("=", 1)
        path = spec
        d = np.memmap(path, DT, mode="r")
        n = len(d)
        R = {}
        for rname, a, b in RANGES:
            if a >= n:
                continue
            b2 = min(b, n)
            acc = {k: np.zeros((nz, npm, nt)) for k in ("n", "fin", "tf", "fx", "pp", "win_n", "win_fin", "win_tf",
                                                         "best_tf", "best_fx", "best_pp", "live")}
            bad = 0
            for s0 in range(a, b2, CH):
                s1 = min(b2, s0 + CH)
                r = np.array(d[s0:s1])
                pos = r["pos"].astype(np.int64)
                assert pos[0] == s0 and pos[-1] == s1 - 1, (label, s0, pos[0], pos[-1])
                bad += int((r["c"] != stream[s0:s1]).sum())
                c = np.array(cls[s0:s1])
                z = np.searchsorted(zb, pos, side="right") - 1
                key = (z * npm + (c >> 4)) * nt + (c & 15)
                M = nz * npm * nt

                def add(name, w=None):
                    acc[name] += np.bincount(key, weights=w, minlength=M).reshape(nz, npm, nt)
                fin, tf, fx, pp = (r[k].astype(np.float64) for k in ("fin", "tf", "fx", "pp"))
                add("n"); add("fin", fin); add("tf", tf); add("fx", fx); add("pp", pp)
                win = fin < tf
                add("win_n", win.astype(np.float64)); add("win_fin", fin * win); add("win_tf", tf * win)
                best = np.argmin(np.stack([tf, fx, pp]), axis=0)
                add("best_tf", (best == 0).astype(np.float64)); add("best_fx", (best == 1).astype(np.float64))
                add("best_pp", (best == 2).astype(np.float64))
                add("live", (r["fl"] & 1).astype(np.float64))
            R[rname] = {k: v.tolist() for k, v in acc.items()}
            R[rname]["stream_mismatch"] = bad
            R[rname]["span"] = [a, b2]
            print(label, rname, "records", b2 - a, "byte mismatches", bad, "final B", acc["fin"].sum() / 8, flush=True)
        res["dumps"][label] = R
    # full-stream class counts by zone
    cnt = np.zeros((nz, npm, nt))
    for s0 in range(0, len(cls), 50_000_000):
        s1 = min(len(cls), s0 + 50_000_000)
        c = np.array(cls[s0:s1])
        pos = np.arange(s0, s1, dtype=np.int64)
        z = np.searchsorted(zb, pos, side="right") - 1
        key = (z * npm + (c >> 4)) * nt + (c & 15)
        cnt += np.bincount(key, minlength=nz * npm * nt).reshape(nz, npm, nt)
    res["full_counts"] = cnt.tolist()
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main()
