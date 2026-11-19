#!/usr/bin/env python3
"""analyze.py <run dir> [...]: slot-07 table: per slice and variant ΔCE vs the frozen model, the full-stream S proxy,
a CPU-hour estimate of the update rule and KB of S per CPU-hour.

ΔS proxy (bytes)   = 0.93 · ΔCE[bits/token] · 487,298,491 / 8        (slot 01/05; 1 bit/token = 56.65 MB)
                      i.e. it assumes the slice's ΔCE holds over the whole stream (PROJECTION).
CPU hours (PROJECTION, not measured): the transformer forward is 26.5 h of the run (slot 02) over 543.8 M rows,
of which 487.3 M are scored. A variant's extra time is
  head      (logit bias, unembedding row gains, prior-mixing head): O(V + D) per graded row  -> 0.02-0.1 h
  udelta    float V×D delta (160 KB, L2-resident): one V×D float GEMV per row + one rank-1 V×D update per graded
            row, ~5 µs per pass and row at ~8 GMAC/s (AVX2)  -> 0.68 · (1 + 1/ge) h, high end ×2
            (for scale: the fast-weight head, a heavier V×D float pass per read row, measures 3.0 h)
  deep      gradient through L_c of the 16 layers for every graded row, local (no back-propagation into other
            rows' states), batched over the chunk (GEMM, not GEMV: float weights do not fit the caches),
            backward per row and layer = CB × its forward time, CB 2 … 4  -> CB · (L_c / 16) · 26.5 · (487.3 / 543.8) / ge h
The GPU gradient is the full one (through attention/KDA into the context); the CPU rule above is the local one.
For head and udelta variants the two are identical; for deep variants the GPU number is an upper bound on what
the local rule achieves (to be checked).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

N_SCORED = 487_298_491
BYTES_PER_BIT = 0.93 * N_SCORED / 8
H_FWD, H_MM = 26.5, 15.3
ROWS, SCORED_ROWS = 543.8e6, 487.3e6


def classify(v):
    if v.get("frozen"):
        return "frozen", 0
    deep_layers = 0
    pats = v.get("gain", []) + v.get("bias", []) + v.get("native", []) + [x["re"] for x in v.get("lora", [])]
    for p in pats:
        if p in ("^unembedding$", r"^logit_mixing_head\.weight$"):
            continue
        if "1[2-5]" in p:
            deep_layers = max(deep_layers, 4)
        else:
            deep_layers = 16
    if deep_layers:
        return "deep", deep_layers
    if v.get("udelta"):
        return "udelta", 0
    return "head", 0


def hours(v, cls, L, hi=False):
    """(projection) extra CPU hours of the update rule; hi=False/True gives the low/high end of the range"""
    ge = int(v.get("grad_every", 1))
    if cls == "frozen":
        return 0.0
    h = 0.0
    if cls == "head":
        return 0.1 if hi else 0.02
    if v.get("udelta"):
        # float V×D GEMV per row (dU, 160 KB, L2-resident) + rank-1 update per graded row; ~5 µs per pass and row
        # (8 GMAC/s AVX2) -> 0.68 h per pass over 488 M rows; high end x2
        h += 0.68 * (1 + 1 / ge) * (2 if hi else 1)
    if cls == "deep":
        cb = 4.0 if hi else 2.0
        h += cb * (L / 16) * H_FWD * (SCORED_ROWS / ROWS) / ge
    return h


def load(run):
    out = {}
    for f in sorted(glob.glob(os.path.join(run, "*", "*.json"))):
        if os.path.basename(f).startswith("check_"):
            continue
        r = json.load(open(f))
        if "bits_per_tok" not in r:
            continue
        sl = os.path.basename(os.path.dirname(f))
        r["_npz"] = f[:-5] + ".npz"
        out.setdefault(sl, {})[r["name"]] = r
    return out


def halves(r, fr):
    """ΔCE (bits/token) over the first and second half of the slice's chunks (same chunking only)"""
    a, b = np.load(r["_npz"]), np.load(fr["_npz"])
    if len(a["nats"]) != len(b["nats"]):
        return None
    n = len(a["nats"]) // 2
    res = []
    for s in (slice(0, n), slice(n, None)):
        d = (a["nats"][s].sum() - b["nats"][s].sum()) / a["scored"][s].sum() / np.log(2)
        res.append(d)
    return res


def main():
    rows = []
    for run in sys.argv[1:]:
        for sl, vs in load(run).items():
            frozen = {}
            for name, r in vs.items():
                if r["variant"].get("frozen"):
                    frozen[(r["meta"]["chunk_rows"], r["meta"].get("split", False))] = r
            f0 = frozen.get((16384, False)) or next(iter(frozen.values()), None)
            if f0 is None:
                continue
            for name, r in sorted(vs.items()):
                v = r["variant"]
                fr = frozen.get((r["meta"]["chunk_rows"], r["meta"].get("split", False)), f0)
                d = r["bits_per_tok"] - f0["bits_per_tok"]
                cls, L = classify(v)
                h2, h3 = hours(v, cls, L, False), hours(v, cls, L, True)
                dS = d * BYTES_PER_BIT
                hv = halves(r, fr) if fr is not None else None
                rows.append([sl, name, cls, L, int(v.get("grad_every", 1)), r["meta"]["chunk_rows"],
                             int(r["meta"].get("split", False)), r["n_params"], "%.6f" % r["bits_per_tok"],
                             "%+.6f" % d, "%+.2f%%" % (100 * d / f0["bits_per_tok"]),
                             "%+.0f" % (dS / 1e3), "%.2f-%.2f" % (h2, h3),
                             ("%.0f-%.0f" % (-dS / 1e3 / h3, -dS / 1e3 / h2)) if h2 > 0 else "-",
                             ("%+.5f/%+.5f" % tuple(hv)) if hv else "-",
                             "%.0f/%.0f" % (r["t_fwd"], r["t_bwd"])])
    hdr = ["slice", "variant", "class", "L_c", "ge", "K", "split", "params", "bits/tok", "dCE", "dCE%",
           "dS_KB(proj)", "cpu_h(lo-hi)", "KB/h", "dCE 1st/2nd half", "gpu_s fwd/bwd"]
    print("\t".join(hdr))
    for r in rows:
        print("\t".join(str(x) for x in r))


if __name__ == "__main__":
    main()
