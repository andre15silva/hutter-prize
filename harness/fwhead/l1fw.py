#!/usr/bin/env python3
"""l1fw.py <control dir> <arm dir> [...]: slot 47 L1 comparison of FW-rule arms.

Per run dir (l1run47 result: l1_dump.bin = slot 09's 24-byte per-byte record, fwlite.bin = 12-byte per FW update
record p_fw[y], p_main[y], y when FW47 lite was on):
  * coder bytes (sum of the per-byte final cost / 8) over the common prefix and per 10-MB stream window, arm - control;
  * the transformer's own cost (must be identical for rule-only arms), and the engine's FW-head CE / static-mix CE
    from fwlite (bits/token), when both runs have it;
  * full-stream extrapolation by FW-update count: dS = d_prefix * 487,298,491 / n_updates_prefix.
"""
import math
import os
import sys

import numpy as np

REC = np.dtype([("pos", "<u4"), ("byte", "u1"), ("flags", "u1"), ("mb", "u1"), ("ml", "u1"),
                ("fin", "<f4"), ("tf", "<f4"), ("fx", "<f4"), ("pp", "<f4")])
LITE = np.dtype([("pf", "<f4"), ("pm", "<f4"), ("y", "u1"), ("pad", "u1", 3)])
N_SCORED_FULL = 487298491


def load(d):
    r = np.memmap(os.path.join(d, "l1_dump.bin"), REC, "r")
    lite = os.path.join(d, "fwlite.bin")
    lt = np.memmap(lite, LITE, "r") if os.path.exists(lite) and os.path.getsize(lite) else None
    return r, lt


def mix(pm, pf):
    best = None
    for a in np.linspace(0.05, 0.95, 19):
        c = -np.log2(a * pm + (1 - a) * pf).mean()
        if best is None or c < best[0]:
            best = (c, a)
    return best


def main():
    cd = sys.argv[1]
    c, clt = load(cd)
    for ad in sys.argv[2:]:
        a, alt = load(ad)
        n = min(len(c), len(a))
        cf = c["fin"][:n].astype(np.float64)
        af = a["fin"][:n].astype(np.float64)
        d = af - cf
        dtf = (a["tf"][:n].astype(np.float64) - c["tf"][:n]).sum() / 8
        print("== %s vs %s: %d common bytes; coder %+.1f B (control %.0f B); transformer-alone %+.1f B" % (
            os.path.basename(ad), os.path.basename(cd), n, d.sum() / 8, cf.sum() / 8, dtf))
        W = 10_000_000
        for w0 in range(0, n, W):
            w1 = min(n, w0 + W)
            print("   %5.1f-%5.1f MB  %+9.1f B" % (w0 / 1e6, w1 / 1e6, d[w0:w1].sum() / 8))
        if alt is not None:
            m = len(alt)
            pf, pm = alt["pf"].astype(np.float64), alt["pm"].astype(np.float64)
            line = "   arm FW updates %d: CE main %.6f fw %.6f mix %.6f (a %.2f)" % ((m, -np.log2(pm).mean(),
                                                                                    -np.log2(pf).mean()) + mix(pm, pf))
            print(line)
            if clt is not None:
                k = min(m, len(clt))
                cpf, cpm = clt["pf"][:k].astype(np.float64), clt["pm"][:k].astype(np.float64)
                same_main = np.abs(cpm - pm[:k]).max()
                cm, ca = mix(cpm, cpf)
                am, aa = mix(pm[:k], pf[:k])
                print("   control on the same %d updates: fw %.6f mix %.6f (a %.2f); arm - control: fw %+.6f mix %+.6f "
                      "(max |d p_main| %.1e)" % (k, -np.log2(cpf).mean(), cm, ca,
                                                 -np.log2(pf[:k]).mean() + np.log2(cpf).mean(), am - cm, same_main))
            print("   extrapolated by update count: dS = %+.0f B x %d / %d = %+.1f KB" % (
                d.sum() / 8, N_SCORED_FULL, m, d.sum() / 8 * N_SCORED_FULL / m / 1000))


if __name__ == "__main__":
    main()
