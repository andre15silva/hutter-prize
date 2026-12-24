#!/usr/bin/env python3
"""Slot 110 gate 2 (T036/T039/T106): paper certificate for dense capacity at lower bits per weight.

    python3 cert110.py [--out DIR]          (standard library only, seconds)

dS(m, b, beta, pt, kappa, copies, r) = copies * (m * N0 * b / 8 - C0) + K(pt) * dCE  [+ time charge]
  dCE   = -beta * ln m + kappa * P(ln(b0 / b))               capacity gain minus the low-bit penalty at fixed N
  P(x)  = a x + c x^2, fitted (least squares, through 0) to the full-scale QAT arms at fixed N (notes 04/28, 51):
          x = ln(container ratio) vs a same-parent reference, y = strict CE change
  kappa = harshness scale: 1 = as measured (warm-started QAT, h ~ 1.9); 0.53 = h 1 (literature level); 0.25; 0 = free bits
  hours = 52.1 - T_MM + T_MM * m / r(b)   (matmuls 15.3 h scale with params / kernel speed; all other transformer and
          CPU-stack time held constant: generous to the wide model)
  fits  = hours <= 53.5 (our rule).  'buyback' variant: hours above 53.5 bought from the CPU stack at 77 KB/h, <= 10 h.
  r(b)  = matmul speed per weight vs today's int4 kernel: 1.0 for b >= 2.5 (int4 kernel), gate 1's measured r_min
          (exact kernels) for 2-bit / ternary, the lossy int8-table bound, and a hypothetical 2.5x for reference.
"""
import argparse
import itertools
import json
import math
import os

N_TOK = 487_298_491
N0 = 9_285_596
C0 = 3_483_102                 # p2l2x20 container per copy (the recipe line); b0 = 8 C0 / N0
B0 = 8 * C0 / N0
H_NOW, H_RULE, T_MM = 52.1, 53.5, 15.3
KB_PER_H, BUYBACK_MAX_H = 77_000.0, 10.0

# full-scale QAT arms at fixed N (strict CE, exact container bytes): (name, ref container, ref CE, container, CE)
ARMS = [
    ("l1x20 vs l2x20 (rec parent)", 3_502_704, 1.4134116, 3_985_818, 1.4022422),
    ("l3x20 vs l2x20 (rec parent)", 3_502_704, 1.4134116, 3_252_482, 1.4262973),
    ("p2l15x vs p2l2x20 (parent2)", 3_483_102, 1.4137141, 3_689_213, 1.4074837),
    ("p2l26x vs p2l2x20 (parent2)", 3_483_102, 1.4137141, 3_321_868, 1.4210661),
    ("s51q3 native +-3 grid, e3 (slot 51)", 1.0, 0.0, 1 / 1.365, 0.066),
    ("s51t1 ternary, e1 unconverged (slot 51)", 1.0, 0.0, 1 / 3.84, 0.604),
]


def fit_penalty(arms):
    pts = [(math.log(rc / c), ce - rce) for _, rc, rce, c, ce in arms]
    sxx = sum(x * x for x, _ in pts); sx3 = sum(x ** 3 for x, _ in pts); sx4 = sum(x ** 4 for x, _ in pts)
    sxy = sum(x * y for x, y in pts); sx2y = sum(x * x * y for x, y in pts)
    det = sxx * sx4 - sx3 * sx3
    a = (sxy * sx4 - sx3 * sx2y) / det
    c = (sxx * sx2y - sx3 * sxy) / det
    return a, c, pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    ap.add_argument("--r-exact", type=float, default=1.28)   # gate 1 r_min (2-bit 1.283, ternary 1.316)
    ap.add_argument("--r-lossy", type=float, default=1.58)   # gate 1 lossy int8-table bound (pair, r_min over conds)
    a_ = ap.parse_args()
    a, c, pts = fit_penalty(ARMS)
    a_nt, c_nt, _ = fit_penalty(ARMS[:5])                      # without the unconverged ternary point
    P = lambda x: a * x + c * x * x
    lines = []
    out = lambda s="": (print(s), lines.append(s))
    out(f"b0 = {B0:.3f} bits/weight (container per copy {C0:,} B, N0 {N0:,})")
    out("eps_b fit P(x) = a x + c x^2, x = ln(container ratio) at fixed N:")
    for (n, *_), (x, y) in zip(ARMS, pts):
        out(f"  {n:42s} x {x:+.3f}  dCE {y:+.4f}  fit {P(x):+.4f}")
    out(f"  a = {a:.4f}, c = {c:.4f}  (local elasticity at b0: {a:.3f} bits/token per e-fold of bytes); "
        f"without the ternary point: a = {a_nt:.4f}, c = {c_nt:.4f}")
    out(f"  penalty at 2.0 b/w {P(math.log(B0/2.0)):.3f}, 1.6 b/w {P(math.log(B0/1.6)):.3f}, "
        f"1.3 b/w {P(math.log(B0/1.3)):.3f}, 1.0 b/w {P(math.log(B0/1.0)):.3f} bits/token (kappa 1)")

    MS = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
    BS = [B0, 2.5, 2.0, 1.6, 1.3, 1.0]
    BETAS = [0.07, 0.12, 0.165, 0.20]
    PTS = [0.51, 0.765]
    KAPPAS = [1.0, 0.53, 0.25, 0.0]
    RSC = {"measured-exact": a_.r_exact, "lossy-bound": a_.r_lossy, "hypothetical-2.5": 2.5}

    def r_of(b, sc):
        return 1.0 if b >= 2.5 else RSC[sc]

    rows = []
    for m, b, beta, pt, kap, copies, sc in itertools.product(MS, BS, BETAS, PTS, KAPPAS, (2, 1), RSC):
        K = pt * N_TOK / 8
        dce = -beta * math.log(m) + kap * P(math.log(B0 / b))
        dsw = copies * (m * N0 * b / 8 - C0)
        h = H_NOW - T_MM + T_MM * m / r_of(b, sc)
        ds = dsw + K * dce
        over = max(0.0, h - H_RULE)
        ds_bb = ds + KB_PER_H * (h - H_NOW if h > H_NOW else 0.0) if over <= BUYBACK_MAX_H else float("inf")
        rows.append(dict(m=m, b=round(b, 3), beta=beta, pt=pt, kappa=kap, copies=copies, r=sc, r_val=r_of(b, sc),
                         hours=round(h, 2), fits=h <= H_RULE, dS_MB=ds / 1e6, dS_buyback_MB=ds_bb / 1e6,
                         dCE=dce, dweights_MB=dsw / 1e6))
    with open(os.path.join(a_.out, "cert110_grid.tsv"), "w") as f:
        keys = list(rows[0])
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(str(r[k]) for k in keys) + "\n")

    def best(sel, key):
        c_ = [r for r in rows if sel(r) and r[key] != float("inf")]
        return min(c_, key=lambda r: r[key]) if c_ else None

    out("\nBest time-feasible cell (hours <= 53.5, no buyback); dS in MB, negative = better. m=1,b=b0 is today (0).")
    out("copies\tpt\tkappa\tr-scenario\tbeta\tbest dS_MB\tcell (m, b, hours)\t| with CPU buyback: dS_MB, cell")
    summary = {}
    for copies, pt, kap, sc, beta in itertools.product((2, 1), PTS, KAPPAS, RSC, BETAS):
        f = lambda r: r["copies"] == copies and r["pt"] == pt and r["kappa"] == kap and r["r"] == sc and r["beta"] == beta
        b1 = best(lambda r: f(r) and r["fits"], "dS_MB")
        b2 = best(f, "dS_buyback_MB")
        summary[f"{copies}|{pt}|{kap}|{sc}|{beta}"] = (b1["dS_MB"], b2["dS_buyback_MB"])
        out(f"{copies}\t{pt}\t{kap}\t{sc}\t{beta}\t{b1['dS_MB']:+.3f}\t(m {b1['m']}, b {b1['b']}, {b1['hours']} h)\t| "
            f"{b2['dS_buyback_MB']:+.3f} (m {b2['m']}, b {b2['b']}, {b2['hours']} h)")

    out("\nVerdict inputs (copies = 2, the rules):")
    for sc in RSC:
        for kap in KAPPAS:
            v = [summary[f"2|{pt}|{kap}|{sc}|{beta}"] for pt in PTS for beta in BETAS]
            out(f"  r {sc:17s} kappa {kap:4.2f}: best strict dS over beta/pt {min(x[0] for x in v):+.3f} MB; "
                f"with buyback {min(x[1] for x in v):+.3f} MB")
    # harshness threshold: largest kappa at which the best time-feasible cell (copies 2) reaches a target,
    # and the capacity increment (best cell with m > 1 minus best cell at m = 1, i.e. the equal-N bytes-only route)
    def best_ds(kap, pt, beta, sc, mset=None, buyback=False):
        K = pt * N_TOK / 8
        bestv = 0.0
        for m in (mset or [1.0 + 0.05 * i for i in range(61)]):
            for b in [B0] + [B0 - 0.05 * i for i in range(1, 50) if B0 - 0.05 * i >= 0.8]:
                h = H_NOW - T_MM + T_MM * m / r_of(b, sc)
                if h > H_RULE and not (buyback and h - H_RULE <= BUYBACK_MAX_H):
                    continue
                ds = 2 * (m * N0 * b / 8 - C0) + K * (-beta * math.log(m) + kap * P(math.log(B0 / b)))
                if buyback and h > H_NOW:
                    ds += KB_PER_H * (h - H_NOW)
                bestv = min(bestv, ds)
        return bestv / 1e6

    out("\nHarshness thresholds (fine grid m 1..4 step 0.05, b 0.8..3.0 step 0.05; copies 2, strict time):")
    out("r-scenario\tpt\tbeta\tkappa* for -0.5 MB\tkappa* for -2 MB\tbest dS at kappa 1 / 0.53\tcapacity increment (m>1 over m=1) at kappa 0.53 / 0.25")
    for sc in RSC:
        for pt in PTS:
            for beta in (0.12, 0.2):
                def kstar(tgt):
                    lo, hi = 0.0, 1.5
                    if best_ds(lo, pt, beta, sc) > tgt:
                        return float("nan")
                    for _ in range(30):
                        mid = (lo + hi) / 2
                        if best_ds(mid, pt, beta, sc) <= tgt:
                            lo = mid
                        else:
                            hi = mid
                    return lo
                inc = [best_ds(k, pt, beta, sc) - best_ds(k, pt, beta, sc, mset=[1.0]) for k in (0.53, 0.25)]
                out(f"{sc}\t{pt}\t{beta}\t{kstar(-0.5):.3f}\t{kstar(-2.0):.3f}\t"
                    f"{best_ds(1.0, pt, beta, sc):+.3f} / {best_ds(0.53, pt, beta, sc):+.3f}\t{inc[0]:+.3f} / {inc[1]:+.3f}")
    with open(os.path.join(a_.out, "cert110_report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    json.dump({"a": a, "c": c, "a_no_ternary": a_nt, "c_no_ternary": c_nt, "summary": summary},
              open(os.path.join(a_.out, "cert110.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
