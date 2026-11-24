#!/usr/bin/env python3
"""fit44.py: slot 44's predictions (pre-registered rule, board/log.md 2026-11-24T14:35Z).

Evals: every EVAL line in <arm>/jobs/*/logs/train-*.log plus <arm>/train/result.json (rx7q restarts result.json on
resume), for slot 44's arms and slot 33's references (ftlr0.0005/ctl, ctl2). G_k = arm - reference at an epoch,
OLS line in x = ln(N_ctl,k / N_full) through the three rungs (fit33.linfit), prediction = intercept, band 2 SE.
dS = K r dCE + 2 dB + 85 KB/h dT. Writes runs/44-ladder/fit44.json and prints the table.
"""
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "slot33"))
import fit33  # noqa: E402

W = os.environ["HP_WORK"]
ROOT = os.path.join(W, "runs", "44-ladder")
L33 = os.path.join(W, "runs", "33-ladder")
RUNGS = ["k40", "k20", "k10"]
K = 0.765 * 487298491 / 8
KBH = 85e3
# arm: (reference arm dir pattern, primary epoch, secondary epochs, r values, dB bytes of S (2x container), dT hours)
ARMS = {
    "sel": ("33ctl", 16, [4, 8], [1.0], 2 * 8, (0.06, 0.18)),
    "vmr": ("33ctl", 16, [4, 8], [1.0], 2 * 5788, (0.2, 0.5)),
    "adm": ("33ctl", 16, [4, 8], [1.0, 0.2], 0, (0.0, 0.0)),
    "wd4": ("33ctl", 16, [4, 8], [1.0, 0.2], 0, (0.0, 0.0)),
    "wd0": ("33ctl", 16, [4, 8], [1.0, 0.2], 0, (0.0, 0.0)),
    "tk": ("uk", 28, [8, 16], [1.0], -889918, (0.0, 0.0)),
}
TIE_BREAK_EVEN = 889918 / K


def evals(arm):
    out = {}
    for f in sorted(glob.glob(os.path.join(arm, "jobs", "*", "logs", "train-*.log"))):
        for line in open(f, errors="replace"):
            if line.startswith("EVAL "):
                try:
                    r = json.loads(line[5:])
                except ValueError:
                    continue
                ep = r.get("epoch")
                if ep is not None and "bits_per_tok" in r:
                    out[int(ep)] = r["bits_per_tok"]
    p = os.path.join(arm, "train", "result.json")
    if os.path.exists(p):
        for r in json.load(open(p)).get("evals", []):
            if r.get("epoch") is not None and "bits_per_tok" in r:
                out[int(r["epoch"])] = r["bits_per_tok"]
    return out


def ref_dir(rung, ref):
    if ref == "33ctl":
        return os.path.join(L33, rung, "ftlr0.0005", "ctl")
    return os.path.join(ROOT, rung, ref)


def noise(rung, ep):
    a = evals(os.path.join(L33, rung, "ftlr0.0005", "ctl2"))
    b = evals(os.path.join(L33, rung, "ftlr0.0005", "ctl"))
    e = min(ep, 16)
    return abs(a[e] - b[e]) if e in a and e in b else 0.0


def predict(name, ep):
    ref = ARMS[name][0]
    xs, ys, sg, per = [], [], [], {}
    for r in RUNGS:
        a = evals(os.path.join(ROOT, r, name))
        c = evals(ref_dir(r, ref))
        if ep in a and ep in c:
            g = a[ep] - c[ep]
            per[r] = g
            xs.append(fit33.x_of(r))
            ys.append(g)
            sg.append(noise(r, ep))
    out = {"epoch": ep, "rungs": per}
    if len(xs) >= 2:
        a, b, se, rms = fit33.linfit(xs, ys, sg)
        out.update(pred=a, band=2 * se, slope=b, resid_rms=rms, n=len(xs))
    return out


def main():
    res = {}
    print("%-4s %-4s %-28s %-22s %-40s %s" % ("arm", "ep", "gaps k40 / k20 / k10", "pred dCE ± 2SE",
                                              "dS MB (r=1) [band]", "verdict"))
    for name, (ref, ep, sec, rs, dB, dT) in ARMS.items():
        rows = {}
        for e in [ep] + sec:
            p = predict(name, e)
            rows[e] = p
            if "pred" not in p:
                print("%-4s %-4d %s" % (name, e, "incomplete: %s" % p["rungs"]))
                continue
            gaps = " / ".join("%+.4f" % p["rungs"].get(r, float("nan")) for r in RUNGS)
            line = "%-4s %-4d %-28s %+.4f ± %.4f" % (name, e, gaps, p["pred"], p["band"])
            if e == ep:
                cost = dB + KBH * dT[0], dB + KBH * dT[1]
                ds = {}
                for r in rs:
                    mid = K * r * p["pred"] + (cost[0] + cost[1]) / 2
                    lo = K * r * (p["pred"] - p["band"]) + cost[0]
                    hi = K * r * (p["pred"] + p["band"]) + cost[1]
                    ds["r=%g" % r] = {"mid_MB": mid / 1e6, "lo_MB": lo / 1e6, "hi_MB": hi / 1e6}
                p["dS"] = ds
                p["costs_B"] = {"dB": dB, "dT_B": [KBH * dT[0], KBH * dT[1]]}
                d1 = ds["r=1"]
                wrong = [rg for rg in ("k20", "k10") if rg in p["rungs"] and
                         ((p["rungs"][rg] >= TIE_BREAK_EVEN) if name == "tk" else (p["rungs"][rg] >= 0))]
                kill = d1["lo_MB"] > -0.1 or len(wrong) == 2 or (name == "tk" and p["pred"] > 0.016)
                p["verdict"] = "KILL" if kill else "PASS"
                p["wrong_sign_rungs"] = wrong
                line += "   %+.3f [%+.3f, %+.3f]" % (d1["mid_MB"], d1["lo_MB"], d1["hi_MB"])
                if "r=0.2" in ds:
                    line += " (r=.2 %+.3f)" % ds["r=0.2"]["mid_MB"]
                line += "   " + p["verdict"]
            print(line)
        res[name] = rows
    res["_meta"] = {"K": K, "tie_break_even_dCE": TIE_BREAK_EVEN, "KB_per_h": KBH / 1e3}
    json.dump(res, open(os.path.join(ROOT, "fit44.json"), "w"), indent=1)
    # raw table of every eval
    print("\n== evals (bits/token)")
    for r in RUNGS:
        for name in list(ARMS) + ["uk"]:
            e = evals(os.path.join(ROOT, r, name))
            if e:
                print(r, name, " ".join("e%d:%.6f" % (k, v) for k, v in sorted(e.items())))
        c = evals(os.path.join(L33, r, "ftlr0.0005", "ctl"))
        print(r, "ctl(33)", " ".join("e%d:%.6f" % (k, v) for k, v in sorted(c.items())))


if __name__ == "__main__":
    main()
