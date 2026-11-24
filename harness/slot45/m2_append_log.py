#!/usr/bin/env python3
"""Slot 45: append the M2 result of one slice to board/log.md (append-only), run by a dependent Slurm job."""
import json
import sys
import time

res = json.load(open(sys.argv[1])); label = sys.argv[2]
lines = ["", "## %s — slot 45 — M2 hindsight mixer, slice %s (automatic entry from job output %s)" % (
    time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), label, sys.argv[1])]
ob = res["online_bits"]
lines.append("* %d fresh transformer-live bits; online stages (bits): m1raw %.0f, after SSE %.0f, after BITLSTM %.0f, final %.0f;"
             " tf alone %.0f." % (res["n_bits"], ob["m1"], ob["ppred"], ob["pbitl"], ob["fin"], ob["tf"]))
for fam, ref in (("row24_vs_m1raw", "m1raw"), ("row24+final_vs_final", "final")):
    if fam in res:
        f = res[fam]
        lines.append("* %s (vs online %s): " % (fam, ref) + "; ".join(
            "%s in-sample %+.4f %% / cross-fitted %+.4f %%" % (k, -v["gain_insample_pct"], -v["gain_crossfit_pct"])
            for k, v in f.items()) + " (negative = the hindsight mixer codes fewer bits).")
best = max(res.get("row24+final_vs_final", {}).values(), key=lambda v: v["gain_crossfit_pct"], default=None)
if best:
    g = best["gain_crossfit_pct"]
    verdict = "mixer at its bound" if g < 0.1 else ("small slack" if g < 0.5 else "dig")
    lines.append("* Pre-registered decision on the best cross-fitted residual mixer: %.4f %% → **%s**; full-stream"
                 " scale ≈ %.0f KB (× 83.3 MB transformer-live payload)." % (g, verdict, g / 100 * 83.3e6 / 1e3))
open(sys.argv[3], "a").write("\n".join(lines) + "\n")
