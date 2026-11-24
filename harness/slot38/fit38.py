#!/usr/bin/env python3
"""fit38.py [--units units38.json] [--json out.json]: slot 38's ladder predictions for prune arms.

For each arm name under runs/38-prune/ladder/<rung>/<name>: gap G_k(E) = arm - matched control (slot 33's
runs/33-ladder/<rung>/ftlr0.0005/ctl, same parent / plan / seed / data order) at E = 1, 2, 4, 8, 16; the slot-33 line
G = a + b x, x = ln(N_ctl,k / N_full), read at x = 0 with a 2-SE band (per-rung noise floor = ctl2 - ctl at lr 5e-4,
1.1e-4, or the fit's rms if larger: fit33.linfit). Then the S verdict:
    dS = K * dCE_full - S_saved(spec),   K = 46,597,918 B of S per bit/token, S_saved from units38.json
and the same with slot 33's prune-calibration factor (prune targets came out at 0.71 / 0.79 of the truth at lr 5e-4:
prediction / 0.75) as a sensitivity. Kill (pre-registered): dS(e16) >= 0, or the band's best end does not reach
-0.2 MB.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "slot33"))
from fit33 import linfit, x_of  # noqa: E402

W = os.environ["HP_WORK"]
ROOT = os.path.join(W, "runs", "38-prune", "ladder")
CTL = os.path.join(W, "runs", "33-ladder", "%s", "ftlr0.0005", "ctl")
K = 0.765 * 487298491 / 8
RUNGS = ["k40", "k20", "k10"]
NOISE = 1.1e-4
CAL = 0.75


def evals(arm):
    out = {}
    res = os.path.join(arm, "train", "result.json")
    srcs = []
    if os.path.exists(res):
        srcs += [e for e in json.load(open(res)).get("evals", [])]
    for lg in sorted(glob.glob(os.path.join(arm, "jobs", "*", "logs", "train-*.log"))):
        for line in open(lg, errors="replace"):
            if line.startswith("EVAL "):
                try:
                    srcs.append(json.loads(line[5:]))
                except ValueError:
                    pass
    for e in srcs:
        if e.get("tag") == "final":
            continue
        if e.get("epoch") is not None:
            out[int(e["epoch"])] = e["bits_per_tok"]
    return out


def s_saved(units, spec):
    return sum(units[t]["S_B"] for t in spec.split("+"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", default=os.path.join(W, "runs", "38-prune", "units38.json"))
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    U = json.load(open(a.units))["units"]
    ctl = {r: evals(CTL % r) for r in RUNGS}
    names = sorted({os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "k*", "*"))})
    out = {}
    for name in names:
        cfgp = glob.glob(os.path.join(ROOT, "k*", name, "cfg.src.json"))
        spec = json.load(open(cfgp[0]))["_slot38"]["spec"]
        sv = s_saved(U, spec)
        line = {"spec": spec, "S_saved_B": sv, "be_dce": sv / K, "gaps": {}, "fit": {}}
        print("== %s  spec %s  S saved %.0f KB  break-even dCE %.5f" % (name, spec, sv / 1e3, sv / K))
        for ep in (1, 2, 4, 8, 16):
            xs, ys = [], []
            for r in RUNGS:
                e = evals(os.path.join(ROOT, r, name))
                if ep in e and ep in ctl[r]:
                    xs.append(x_of(r))
                    ys.append(e[ep] - ctl[r][ep])
                    line["gaps"].setdefault(r, {})[ep] = ys[-1]
            g = "  ".join("%s %+.4f" % (r, line["gaps"][r][ep]) for r in RUNGS if ep in line["gaps"].get(r, {}))
            if len(xs) == 3:
                f = linfit(xs, ys, [NOISE] * 3)
                pa, pb, se, rms = f
                ds = K * pa - sv
                band = (K * (pa - 2 * se) - sv, K * (pa + 2 * se) - sv)
                dsc = K * pa / CAL - sv
                line["fit"][ep] = {"dce": pa, "se": se, "slope": pb, "rms": rms, "dS": ds, "dS_lo": band[0],
                                   "dS_hi": band[1], "dS_cal": dsc}
                print("  e%-2d %s | pred %+.4f ± %.4f (slope %+.4f) | dS %+.3f MB [%+.3f, %+.3f] | /0.75: %+.3f MB"
                      % (ep, g, pa, 2 * se, pb, ds / 1e6, band[0] / 1e6, band[1] / 1e6, dsc / 1e6))
            elif g:
                print("  e%-2d %s" % (ep, g))
        f16 = line["fit"].get(16)
        if f16:
            kill = f16["dS"] >= 0 or f16["dS_lo"] > -0.2e6
            line["verdict"] = "KILL" if kill else "PASS"
            print("  verdict (e16, pre-registered): %s" % line["verdict"])
        out[name] = line
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
