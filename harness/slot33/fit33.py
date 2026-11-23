#!/usr/bin/env python3
"""fit33.py [results.tsv]: the ladder's predictions and the pre-registered calibration verdict.

calib   : for each target C1..C5 the rung gaps G_k (arm - control at the target epoch), the least-squares line
          G = a + b x, x = ln(N_ctl,k / N_full), prediction a with a 2-SE band, and the verdict
          (board/slots/33-scaling-ladder.md "Pre-registration"). Secondary predictors are printed, not judged.
scratch : per rung and design, the cooled losses L(E) at E = 16/32/64/128, a fit L(E) = L_inf + A E^-alpha, the
          gaps to the control at each E and at L_inf, and their extrapolation to x = 0 (same line as calib).
All numbers are bits/token of the rung's own in-sample eval (token = coder-stream byte). Bits per enwik9 byte
~ bits/token x 0.48804 (488,038,367 tokens per 10^9 bytes; the rungs are uniform document samples, so the ratio is
taken as the full stream's - an approximation, not measured per rung).
"""
import csv
import json
import math
import os
import sys

W = os.environ["HP_WORK"]
ROOT = os.path.join(W, "runs", "33-ladder")
N_FULL = 9285596
TOK_PER_BYTE = 488038367 / 1e9
NCTL = {"k40": 267456, "k20": 493864, "k10": 966076}
RUNGS = ["k40", "k20", "k10"]
# id, mode, arm, ref, primary epoch, actual primary, secondary epoch, actual secondary
TARGETS = [
    ("C1 w1536", "ft", "w15", "ctl", 16, -0.0205, 4, -0.0054),
    ("C2 p768", "ft", "p075", "ctl", 4, +0.0386, None, None),
    ("C3 p512", "ft", "p05", "ctl", 16, +0.0712, 4, +0.0820),
    ("C4 win1024", "ft", "win1024", "ctl", 16, +0.0080, 4, +0.0069),
    ("C5 T2 tie", "tie", "t2", "u2", 28, +0.0827, 8, +0.0697),
]
CE_FULL_CTL = {4: 1.4063027, 16: 1.3863909}      # recovery control (bf16), for the relative-gap secondary


def load(path):
    T = {}
    for r in csv.DictReader(open(path), delimiter="\t"):
        if r["mode"].startswith("train:"):
            continue
        try:
            ep = int(float(r["epoch"]))
        except ValueError:
            continue
        T[(r["rung"], r["mode"], r["arm"], ep)] = float(r["bits_per_tok"])
    return T


def x_of(rung):
    return math.log(NCTL[rung] / N_FULL)


def linfit(xs, ys, sig):
    n = len(xs)
    xb = sum(xs) / n
    sxx = sum((x - xb) ** 2 for x in xs)
    if n < 2 or sxx == 0:
        return None
    b = sum((x - xb) * (y - sum(ys) / n) for x, y in zip(xs, ys)) / sxx
    a = sum(ys) / n - b * xb
    res = [y - (a + b * x) for x, y in zip(xs, ys)]
    rms = math.sqrt(sum(r * r for r in res) / max(n - 2, 1)) if n > 2 else 0.0
    # a = sum_k w_k y_k (OLS weights at x = 0)
    w = [1.0 / n - xb * (x - xb) / sxx for x in xs]
    s = [max(rms, sk) for sk in sig]
    se = math.sqrt(sum((wk * sk) ** 2 for wk, sk in zip(w, s)))
    return a, b, se, rms


def gap(T, rung, mode, arm, ref, ep):
    k1, k2 = (rung, mode, arm, ep), (rung, mode, ref, ep)
    if k1 in T and k2 in T:
        return T[k1] - T[k2]
    return None


def noise(T, rung, mode, ep, sfx=""):
    g = gap(T, rung, "ft" + sfx, "ctl2", "ctl", ep)
    return abs(g) if g is not None else 0.0


def calib(T, sfx=""):
    out = []
    print("== calibration%s (bits/token; G = arm - control at the target epoch; x = ln(N/N_full))" % (" [" + sfx + "]" if sfx else ""))
    nsign, nfac, ndone = 0, 0, 0
    for tid, mode0, arm, ref, ep, act, ep2, act2 in TARGETS:
        mode = mode0 + sfx
        for e, actual, role in ((ep, act, "primary"), (ep2, act2, "secondary")):
            if e is None:
                continue
            xs, ys, sg, per = [], [], [], {}
            for r in RUNGS:
                g = gap(T, r, mode, arm, ref, e)
                if g is None:
                    continue
                xs.append(x_of(r))
                ys.append(g)
                sg.append(noise(T, r, mode, e if mode0 == "ft" else min(e, 16), sfx))
                per[r] = g
            fit = linfit(xs, ys, sg) if len(xs) >= 2 else None
            line = {"target": tid, "role": role, "epoch": e, "actual": actual, "rungs": per}
            if fit:
                a, b, se, rms = fit
                line.update(pred=a, slope=b, band=2 * se, resid_rms=rms, n_rungs=len(xs))
                top = per.get("k10")
                line["top_rung"] = top
                ce_key = ("k10", mode, ref, e)
                if top is not None and ce_key in T and e in CE_FULL_CTL and mode0 == "ft":
                    line["relative"] = top * CE_FULL_CTL[e] / T[ce_key]
                if len(ys) >= 2 and all(y > 0 for y in ys) or all(y < 0 for y in ys):
                    try:
                        lx = [x for x in xs]
                        ly = [math.log(abs(y)) for y in ys]
                        pf = linfit(lx, ly, [0] * len(ly))
                        line["powerlaw"] = math.copysign(math.exp(pf[0]), ys[0])
                    except (ValueError, TypeError):
                        pass
                if role == "primary" and len(xs) == 3:
                    ndone += 1
                    ok_sign = (a > 0) == (actual > 0)
                    ratio = a / actual
                    ok_fac = 0.5 <= ratio <= 2.0
                    nsign += ok_sign
                    nfac += ok_fac
                    line.update(sign_ok=ok_sign, ratio=ratio, factor2_ok=ok_fac)
            out.append(line)
            print(json.dumps(line, default=lambda v: round(v, 5) if isinstance(v, float) else v))
    verdict = None
    if ndone == 5:
        if nsign == 5 and nfac >= 4:
            verdict = "PASS"
        elif nsign == 5 and nfac >= 3:
            verdict = "PARTIAL"
        else:
            verdict = "FAIL"
    print("== verdict: %s (primary targets complete %d/5, sign right %d, within x2 %d)" % (verdict, ndone, nsign, nfac))
    return out, verdict


def powerfit(Es, Ls):
    """L = Linf + A E^-alpha by a grid over alpha (closed-form Linf, A for each alpha)"""
    best = None
    for i in range(1, 300):
        al = i * 0.01
        z = [E ** -al for E in Es]
        n = len(z)
        zb, lb = sum(z) / n, sum(Ls) / n
        szz = sum((q - zb) ** 2 for q in z)
        if szz == 0:
            continue
        A = sum((q - zb) * (l - lb) for q, l in zip(z, Ls)) / szz
        Li = lb - A * zb
        sse = sum((l - (Li + A * q)) ** 2 for q, l in zip(z, Ls))
        if best is None or sse < best[3]:
            best = (Li, A, al, sse)
    return best


def scratch(T):
    print("== from scratch (cooled WSD losses; gaps to ctl)")
    designs = sorted({k[2].split(".c")[0] for k in T if k[1] == "scratch"})
    res = {}
    for r in RUNGS:
        for d in designs:
            Es, Ls = [], []
            for E in (16, 32, 64, 128):
                k = (r, "scratch", "%s.c%d" % (d, E), max(E // 4, 2))
                if k in T:
                    Es.append(E)
                    Ls.append(T[k])
            if not Es:
                continue
            f = powerfit(Es, Ls) if len(Es) >= 3 else None
            res[(r, d)] = dict(E=Es, L=Ls, fit=f)
            print(r, d, "L(E):", ", ".join("%d:%.5f" % (e, l) for e, l in zip(Es, Ls)),
                  "| Linf %.5f A %.4f alpha %.2f" % f[:3] if f else "")
    for d in designs:
        if d in ("ctl",):
            continue
        for E in (16, 32, 64, 128, "inf"):
            xs, ys, sg = [], [], []
            for r in RUNGS:
                a, c = res.get((r, d)), res.get((r, "ctl"))
                if not a or not c:
                    continue
                if E == "inf":
                    if not a["fit"] or not c["fit"]:
                        continue
                    g = a["fit"][0] - c["fit"][0]
                else:
                    if E not in a["E"] or E not in c["E"]:
                        continue
                    g = a["L"][a["E"].index(E)] - c["L"][c["E"].index(E)]
                c2 = res.get((r, "ctl2"))
                s = 0.0
                if c2 and E != "inf" and E in c2["E"] and E in c["E"]:
                    s = abs(c2["L"][c2["E"].index(E)] - c["L"][c["E"].index(E)])
                xs.append(x_of(r))
                ys.append(g)
                sg.append(s)
            if not ys:
                continue
            fit = linfit(xs, ys, sg) if len(ys) >= 2 else None
            print("scratch gap %-8s E=%-4s rungs %s -> pred(x=0) %s" % (
                d, E, " ".join("%+.4f" % y for y in ys),
                "%+.4f ± %.4f" % (fit[0], 2 * fit[2]) if fit else "-"))
    return res


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results.tsv")
    T = load(path)
    out, verdict = calib(T)
    out2, verdict2 = calib(T, "lr0.0005")
    scratch(T)
    json.dump({"calibration": out, "verdict": verdict, "diagnostic_lr5e-4": out2, "verdict_diagnostic": verdict2}, open(os.path.join(ROOT, "calibration.json"), "w"), indent=1,
              default=str)


if __name__ == "__main__":
    main()
