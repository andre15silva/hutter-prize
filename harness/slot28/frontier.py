#!/usr/bin/env python3
"""Slot 28: the S-optimal transformer size for cmix-neif 2.0's design (in-sample, weights paid twice).

    python3 harness/slot28/frontier.py [--out DIR] [--mc N] [--seed S] [--arms results.tsv]

Standard library only. Writes to DIR (default results/28/): points.tsv (every measured (size, CE) point with its
comparability class), slopes.tsv (local slope estimates), s_of_n.tsv (S(N) grid by scenario), mc.json (Monte Carlo
optimum), thresholds.tsv (pre-registered e16 decision lines of the width sweep), s_of_n-{light,dark}.svg, report.txt.
With --arms (a TSV `arm d_mlp dce_e4 dce_e16` filled from the sweep) the measured points are added to the figure and a
slope is fitted from them.

Model (section 2 of docs/notes/28-size-frontier.md):
  N(d)   = 2,994,140 + 6,144 d                      params of the 2.0 geometry at MLP width d (16 layers x 384 per unit)
  dC(d)  = c_g (d - 1024) if d > 1024 else c_p (d - 1024)    container bytes per copy (c_g 2,490 B/unit measured
           3.20 bits/weight + scale; c_p 2,144-2,368 B/unit from slot 03's re-packed saliency removals)
  dCE(d) = r * (beta / alpha) * (x^-alpha - 1),  x = N(d)/N0   strict CE change; beta = -dCE/dlnN at N0 (bf16),
           alpha = curvature (0 -> log-linear, the flattest-curvature case, an upper bound on any resizing gain),
           r = share of a bf16 capacity change kept after QAT
  dS(d)  = 2 dC(d) + s * dCE(d) * 487,298,491 / 8 + 85 KB/h * max(0, dh(d))   (slot 24 slope s; attempts.tsv time
           charge; dh = 46 s per unit, slot 05; hard limits: 5.3 h headroom, engine d_mlp <= 1248 as built)
Award: dS vs shipped <= -933,890 B; p2l2x20 (the same recipe at d = 1024) is at -132 KB, so resizing must add -802 KB.
"""
import argparse
import json
import math
import os
import random

N_TOK = 487_298_491
N0 = 9_285_596
N_OTHER = N0 - 16 * 384 * 1024          # 2,994,140 non-MLP parameters
C_SHIP = 3_744_629
C_P2 = 3_483_102                        # p2l2x20 container (the recipe a resized model would follow)
AWARD = -933_890                        # dS vs shipped needed for an award (93,388,956 -> 92,455,066)
P2_DS = -132_400                        # p2l2x20 vs shipped at s = 0.742 (own slope, slot 24 section 8)
NEED = AWARD - P2_DS                    # what resizing must add on top of p2l2x20: -801,490 B
S_MID, S_LO, S_HI = 0.765, 0.71, 0.83   # slot 24 (30 % runs; systematic band)
C_G, C_G_BAND = 2490.0, (2365.0, 2615.0)     # growth B/unit/copy (slot 05, 3.20 bits/weight +- 5 %)
C_P, C_P_BAND = 2256.0, (2144.0, 2368.0)     # removal B/unit/copy (slot 03 c09/c12 re-packs: 134..148 B per unit-layer)
SEC_PER_UNIT = 46.0                     # slot 05: +3.25 h for +256 units with measured activity of new units
KB_PER_H = 85_000.0                     # attempts.tsv convention for spent run time
HEADROOM_H = 5.3
ENGINE_DMAX = 1248

CTL_E4, CTL_E16 = 1.4063027453412416, 1.3863909  # recovery run (control) in-run evaluations


def n_of_d(d):
    return N_OTHER + 6144 * d


def k_bytes(s):
    """bytes of S per bit/token of strict transformer CE"""
    return s * N_TOK / 8.0


# ----------------------------------------------------------------------------------------------- measured points
# (id, package, eval, params, bits_per_weight_container, epochs, bf16_ce, strict_ce, container_B, class, source)
# class: F = full 2.0 package, our evaluator (reproduces upstream's 1.40507 exactly): comparable with each other.
#        D = upstream 1.0 package D (beehive's evaluator): comparable only within D.  C = C40 probe package (first
#        40 MB of the stream, 23.8 M positions: memorisation regime): comparable only within C.  X = other data/tokens.
POINTS = [
    # upstream 2.0 chain (N2T 5.3, chain/results/*.json), from beehive's container
    ("up2-b1", "2.0", "bf16", N0, None, "100 (b1)", 1.3475, None, None, "F", "landscape 5.4"),
    ("up2-b2", "2.0", "bf16", N0, None, "200 (b1+b2, cooled)", 1.3450, None, None, "F", "landscape 5.4"),
    ("up2-b3", "2.0", "bf16", N0, None, "600 (b3 not cooled)", 1.3774, None, None, "F", "landscape 5.4"),
    ("up2-shipped", "2.0", "strict", N0, 8 * C_SHIP / N0, "600 + QAT 96 + fp32 16", None, 1.4050691, C_SHIP, "F",
     "chain/results/fp32.json; ours 1.4050719 (L0-full-shipped-strict)"),
    # upstream 1.0 and beehive (package D)
    ("up1-shipped", "D", "strict", 7_800_000, 8 * 3_716_667 / 7.8e6, "1000 + QAT 32 + fp32 6", None, 1.2915, 3_716_667,
     "D", "BH 3.1 (d_mlp 768, 3 KV heads, no AttnRes/VE/prior-logit head)"),
    ("beehive-e100", "D", "bf16", N0, None, "100 (from scratch)", 1.3242, None, None, "D", "BHT phase1 log"),
    ("beehive-e500", "D", "bf16", N0, None, "500", 1.2991, None, None, "D", "BHT phase1 log"),
    ("beehive-e930", "D", "bf16", N0, None, "930 (shipped parent)", 1.2664, None, None, "D", "interpolated e900/e1000"),
    ("beehive-e1344", "D", "bf16", N0, None, "1344", 1.2448, None, None, "D", "BHT phase1 log"),
    ("beehive-shipped", "D", "strict w1536", N0, 8 * 3_649_198 / N0, "930 + QAT 64 + fp32 1", None, 1.27404, 3_649_198,
     "D", "BH 3.1; strict w2048 1.26970"),
    ("beehive-armA", "D", "strict", N0, 8 * 4_374_907 / N0, "930 + QAT 64 (size term last 21)", None, 1.26051,
     4_374_907, "D", "matched_finish_packet.json"),
    ("fx2T-6m", "raw bytes", "int4", 5_868_864, 8 * 2_930_652 / 5_868_864, "320 + QAT 256 + fp32 16", None,
     0.911 / math.log(2), 2_930_652, "X", "FX (0.911 nats/byte); 8m/10m checkpoints published without results"),
    # ours, full package, bf16 (recovery = control of the sweep; parent2 = recovery + 60 cooled epochs)
    ("rec-e0", "2.0", "bf16", N0, None, "0 (de-quantised shipped)", 1.408913, None, None, "F", "l0-train-a/curve.tsv"),
    ("rec-e4", "2.0", "bf16", N0, None, "4 of 60", CTL_E4, None, None, "F", "recovery result.json"),
    ("rec-e16", "2.0", "bf16", N0, None, "16 of 60", CTL_E16, None, None, "F", "recovery result.json"),
    ("rec-e32", "2.0", "bf16", N0, None, "32 of 60", 1.367305, None, None, "F", "recovery result.json"),
    ("rec-e48", "2.0", "bf16", N0, None, "48 of 60", 1.351471, None, None, "F", "recovery result.json"),
    ("recovery", "2.0", "bf16", N0, None, "60", 1.347660, None, None, "F", "L0-full-recovery60"),
    ("parent2", "2.0", "bf16", N0, None, "120 (60 + 60 cooled)", 1.344953, None, None, "F", "L0-full-parent2"),
    # ours, QAT arms (strict fp32 eval of the deployed form + exact NP2 bytes)
    ("qat-l1x20", "2.0", "strict", N0, 8 * 3_985_818 / N0, "rec + QAT 20, lam 2.7e-9", 1.347660, 1.4022422, 3_985_818, "F", "runs/04-qgap"),
    ("qat-l2x20", "2.0", "strict", N0, 8 * 3_502_704 / N0, "rec + QAT 20, lam 5.4e-9", 1.347660, 1.4134116, 3_502_704, "F", "runs/04-qgap"),
    ("qat-l3x20", "2.0", "strict", N0, 8 * 3_252_482 / N0, "rec + QAT 20, lam 8.1e-9", 1.347660, 1.4262973, 3_252_482, "F", "runs/04-qgap"),
    ("qat-l2x40", "2.0", "strict", N0, 8 * 3_430_685 / N0, "rec + QAT 40, lam 5.4e-9", 1.347660, 1.4171037, 3_430_685, "F", "runs/04-qgap"),
    ("qat-p2l15x", "2.0", "strict", N0, 8 * 3_689_213 / N0, "p2 + QAT 20, lam 4.05e-9", 1.344953, 1.4074837, 3_689_213, "F", "runs/04-qgap"),
    ("qat-p2l2x20", "2.0", "strict", N0, 8 * 3_483_102 / N0, "p2 + QAT 20, lam 5.4e-9", 1.344953, 1.4137141, 3_483_102, "F", "runs/04-qgap (best: -132 KB)"),
    ("qat-p2l26x", "2.0", "strict", N0, 8 * 3_321_868 / N0, "p2 + QAT 20, lam 7.0e-9", 1.344953, 1.4210661, 3_321_868, "F", "runs/04-qgap"),
    ("qat-ctl5", "2.0", "strict", N0, 8 * 4_384_454 / N0, "rec + QAT 5, lam 2.7e-9", 1.347660, 1.3985218, 4_384_454, "F", "runs/04-qgap"),
    ("qat-l0-5", "2.0", "strict", N0, 8 * 4_418_612 / N0, "rec + QAT 5, lam 0", 1.347660, 1.3979710, 4_418_612, "F", "runs/04-qgap"),
    ("qat-sgn2", "2.0", "strict", N0, 8 * 3_010_692 / N0, "rec + QAT 20, scale-rate", 1.347660, 1.4600098, 3_010_692, "F", "runs/04-qgap"),
    # unique-parameter variants on the full package (bf16), same compute
    ("tie-u2-e28", "2.0", "bf16", N0, None, "28 from aligned-average start", 1.44836, None, None, "F", "slot 08 (18364378)"),
    ("tie-t2-e28", "2.0", "bf16", 4_763_612, None, "28 from aligned-average start", 1.53105, None, None, "F", "slot 08 (18364376)"),
    ("tie-u2-e8", "2.0", "bf16", N0, None, "8", 1.52464, None, None, "F", "slot 08"),
    ("tie-t2-e8", "2.0", "bf16", 4_763_612, None, "8", 1.59434, None, None, "F", "slot 08"),
    ("hnm-h16-e16", "2.0", "bf16", N0 + 2_103_296, None, "16 of 60 (recovery plan)", 1.387915, None, None, "F",
     "slot 08 (hashed n-gram tables, +2.1 M params, +0.0015 vs control)"),
    ("win1024-e16", "2.0", "bf16", N0, None, "16 of 60 (recovery plan)", 1.394422, None, None, "F", "slot 20 (window 1024)"),
    ("loop-t2-e4", "2.0", "bf16", N0, None, "4 of 60 (recovery plan)", 1.4062615, None, None, "F", "slot 25 (+compute, 0 params)"),
]
# C40 pilots (slot 05, 60 epochs of b1 from the de-quantised shipped weights; in-sample over C40)
C40_EPOCHS = [0, 1, 2, 4, 8, 12, 16, 24, 32, 48, 60]
C40 = {
    768: [1.489194, 1.371496, 1.305326, 1.227530, 1.123520, 1.041762, 0.975229, 0.871853, 0.794016, 0.687116, 0.664275],
    1024: [1.283245, 1.247532, 1.217091, 1.154174, 1.043506, 0.955963, 0.883074, 0.768219, 0.676505, 0.550070, 0.522634],
    1280: [1.283245, 1.248469, 1.225734, 1.161012, 1.034421, 0.931549, 0.846396, 0.712361, 0.602031, 0.453750, 0.421499],
    1536: [1.283245, 1.249748, 1.227013, 1.156350, 1.019214, 0.905999, 0.812576, 0.656913, 0.534688, 0.368654, 0.333336],
}
C40_NTOK = 23_847_433


def lstsq_line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


# ----------------------------------------------------------------------------------------------- slope evidence
def slope_evidence():
    """local slope beta = -dCE/dlnN (bits/token per e-fold of parameters), every source, with its regime"""
    rows = []
    # 1. weight tying (full package, same compute): unique params 4.76 M vs 9.29 M
    for ep, t2, u2 in ((8, 1.59434, 1.52464), (28, 1.53105, 1.44836)):
        for q, lab in ((1.0, "raw"), (1.19, "x1.19 sharing credit (slot 10 proxy)")):
            lr = math.log(N0 / (q * 4_763_612))
            rows.append(("tie e%d %s" % (ep, lab), "F bf16, damaged start, equal compute", (t2 - u2) / lr,
                         "lower bound of its regime (gap grew e8 -> e28)"))
    # 2. beehive vs 1.0 (package D, strict): all-in (architecture + width + recipe)
    lr = math.log(N0 / 7.8e6)
    rows.append(("beehive vs 1.0, strict w1536", "D strict, bundle", (1.2915 - 1.27404) / lr,
                 "upper bound if the other changes helped; 1.0 had 3.81 vs 3.14 bits/param"))
    rows.append(("beehive vs 1.0, strict w2048", "D strict, bundle", (1.2915 - 1.26970) / lr, "same"))
    # 3. C40 pilots (memorisation): fit CE vs lnN per epoch
    for i, ep in enumerate(C40_EPOCHS):
        if ep < 8:
            continue
        xs = [math.log(n_of_d(d)) for d in sorted(C40)]
        ys = [C40[d][i] for d in sorted(C40)]
        a, b = lstsq_line(xs, ys)
        bits_per_param = -b * C40_NTOK / N0
        rows.append(("C40 width fit e%d" % ep, "C bf16, memorisation", -b,
                     "%.2f bits of data per marginal param (in C40 tokens)" % bits_per_param))
    # 4. capacity floor: if marginal params only memorised (~1.5-2 bits/param, C40 e60), on the full package
    for bpp in (1.5, 2.0):
        rows.append(("memorisation floor %.1f bits/param" % bpp, "theory + C40", bpp * N0 / N_TOK,
                     "what a param buys by memorising alone"))
    # 5. break-even and award slopes (log-linear, r = 1)
    return rows


def beta_star(s, c):
    """slope at which dS/dlnN = 0 at d = 1024 (c = B per unit per copy)"""
    return 2 * c / 6144.0 * N0 / k_bytes(s)


def dce(d, beta, alpha, r):
    x = n_of_d(d) / N0
    if alpha < 1e-9:
        g = -math.log(x)
    else:
        g = (x ** (-alpha) - 1.0) / alpha
    return r * beta * g


def ds(d, beta, alpha=0.0, r=1.0, s=S_MID, cg=C_G, cp=C_P, time_charge=True):
    dc = (cg if d > 1024 else cp) * (d - 1024)
    dh = max(0.0, (d - 1024) * SEC_PER_UNIT / 3600.0)
    return 2 * dc + k_bytes(s) * dce(d, beta, alpha, r) + (KB_PER_H * dh if time_charge else 0.0)


def optimum(beta, alpha=0.0, r=1.0, s=S_MID, cg=C_G, cp=C_P, dmin=128, dmax=2048, step=8, time_charge=True):
    best = (0.0, 1024)
    for d in range(dmin, dmax + 1, step):
        v = ds(d, beta, alpha, r, s, cg, cp, time_charge)
        if v < best[0]:
            best = (v, d)
    return best


def beta_for_target(d, target, alpha=0.0, r=1.0, s=S_MID):
    """beta at which dS(d) == target (bisection)"""
    lo, hi = 0.0, 2.0
    f = lambda b: ds(d, b, alpha, r, s) - target
    if (f(lo) > 0) == (f(hi) > 0):
        return float("nan")
    for _ in range(80):
        m = 0.5 * (lo + hi)
        if (f(m) > 0) == (f(lo) > 0):
            lo = m
        else:
            hi = m
    return 0.5 * (lo + hi)


def max_gain_beta(target, alpha=0.0, r=1.0, s=S_MID, side=-1):
    """smallest/largest beta whose optimum on one side reaches dS <= target"""
    bs = [i * 0.0025 for i in range(1, 400)]
    hits = []
    for b in bs:
        v, d = optimum(b, alpha, r, s, dmin=128 if side < 0 else 1024, dmax=1024 if side < 0 else 3072)
        if v <= target:
            hits.append(b)
    if not hits:
        return float("nan")
    return max(hits) if side < 0 else min(hits)


# ----------------------------------------------------------------------------------------------- Monte Carlo
def monte_carlo(n, seed):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        q = rnd.uniform(1.0, 1.19)                  # sharing credit of tied params
        m = rnd.uniform(1.0, 1.3)                   # e28 -> converged growth of the tie gap
        transfer = math.exp(rnd.gauss(0.0, 0.35))   # tie (damaged start, mixed params) -> MLP width of a trained model
        beta = m * transfer * 0.08269 / math.log(N0 / (q * 4_763_612))
        alpha = rnd.uniform(0.0, 0.5)
        r = rnd.uniform(0.8, 1.2)
        s = rnd.uniform(S_LO, S_HI)
        cg = rnd.uniform(*C_G_BAND)
        cp = rnd.uniform(*C_P_BAND)
        v, d = optimum(beta, alpha, r, s, cg, cp, dmin=128, dmax=1440, step=16)  # 1440: run-time headroom
        out.append(dict(beta=beta, alpha=alpha, r=r, s=s, d=d, ds=v,
                        ds512=ds(512, beta, alpha, r, s, cg, cp), ds768=ds(768, beta, alpha, r, s, cg, cp),
                        ds1536=ds(1536, beta, alpha, r, s, cg, cp)))
    return out


def pct(xs, p):
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(p / 100.0 * (len(xs) - 1)))))
    return xs[i]


# ----------------------------------------------------------------------------------------------- figure
def svg(path, mode, scen, arms):
    th = {"light": dict(bg="#fcfcfb", fg="#0b0b0b", fg2="#52514e", grid="#e6e5e0", axis="#bdbcb6",
                        c=["#2a78d6", "#eb6834", "#1baf7a", "#8a5cc2"], award="#c0392b"),
          "dark": dict(bg="#1a1a19", fg="#f0efec", fg2="#c3c2b7", grid="#2e2e2c", axis="#55544f",
                       c=["#3987e5", "#d95926", "#199e70", "#a07ad6"], award="#e0665a")}[mode]
    W, H, ML, MR, MT, MB = 820, 440, 70, 150, 40, 50
    x0, x1 = 256, 1536
    y0, y1 = -1.2, 2.4      # MB of S vs shipped
    X = lambda d: ML + (W - ML - MR) * (d - x0) / (x1 - x0)
    Y = lambda mb: MT + (H - MT - MB) * (y1 - mb) / (y1 - y0)
    font = "font-family=\"-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif\" font-size=\"12\""
    o = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" %s>' % (W, H, W, H, font),
         '<rect width="%d" height="%d" rx="8" fill="%s"/>' % (W, H, th["bg"])]
    for mb in [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]:
        o.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="%s"/>' % (ML, W - MR, Y(mb), Y(mb), th["grid"]))
        o.append('<text x="%d" y="%.1f" text-anchor="end" fill="%s">%+.1f</text>' % (ML - 6, Y(mb) + 4, th["fg2"], mb))
    for d in [256, 512, 768, 1024, 1280, 1536]:
        o.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s"/>' % (X(d), X(d), MT, H - MB, th["grid"]))
        o.append('<text x="%.1f" y="%d" text-anchor="middle" fill="%s">%d</text>' % (X(d), H - MB + 16, th["fg2"], d))
        o.append('<text x="%.1f" y="%d" text-anchor="middle" fill="%s" font-size="10">%.2fM</text>'
                 % (X(d), H - MB + 29, th["fg2"], n_of_d(d) / 1e6))
    o.append('<text x="%d" y="%d" fill="%s">MLP width d_mlp (params below)</text>' % (W // 2 - 90, H - 6, th["fg"]))
    o.append('<text x="14" y="24" fill="%s">S vs cmix-neif 2.0, MB (lower is better); p2l2x20 recipe at each width</text>'
             % th["fg"])
    ya = AWARD / 1e6
    o.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="%s" stroke-dasharray="6 4"/>' % (ML, W - MR, Y(ya), Y(ya), th["award"]))
    o.append('<text x="%d" y="%.1f" fill="%s">award line (-0.934)</text>' % (W - MR + 6, Y(ya) + 4, th["award"]))
    for k, (lab, beta, alpha) in enumerate(scen):
        pts = []
        for d in range(x0, x1 + 1, 16):
            v = (P2_DS + ds(d, beta, alpha)) / 1e6
            pts.append("%.1f,%.1f" % (X(d), Y(max(y0, min(y1, v)))))
        o.append('<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (th["c"][k % 4], " ".join(pts)))
        v = (P2_DS + ds(x1, beta, alpha)) / 1e6
        o.append('<text x="%d" y="%.1f" fill="%s">%s</text>' % (W - MR + 6, Y(max(y0, min(y1, v))) + 4, th["c"][k % 4], lab))
    o.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s"/>' % (X(1024), Y(P2_DS / 1e6), th["fg"]))
    o.append('<text x="%.1f" y="%.1f" fill="%s">p2l2x20</text>' % (X(1024) + 6, Y(P2_DS / 1e6) + 16, th["fg"]))
    for a in arms or []:
        v = (P2_DS + a["ds_est"]) / 1e6
        o.append('<rect x="%.1f" y="%.1f" width="8" height="8" fill="%s"/>' % (X(a["d"]) - 4, Y(v) - 4, th["fg"]))
        o.append('<text x="%.1f" y="%.1f" fill="%s" font-size="10">%s</text>' % (X(a["d"]) + 6, Y(v) - 6, th["fg"], a["arm"]))
    o.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s" stroke-dasharray="2 3"/>'
             % (X(ENGINE_DMAX), X(ENGINE_DMAX), MT, H - MB, th["axis"]))
    o.append('<text x="%.1f" y="%d" fill="%s" font-size="10">engine cap</text>' % (X(ENGINE_DMAX) + 3, MT + 12, th["fg2"]))
    dh = 1024 + HEADROOM_H * 3600 / SEC_PER_UNIT
    o.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="%s" stroke-dasharray="2 3"/>' % (X(dh), X(dh), MT, H - MB, th["axis"]))
    o.append('<text x="%.1f" y="%d" fill="%s" font-size="10">run-time limit</text>' % (X(dh) + 3, MT + 26, th["fg2"]))
    o.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(o) + "\n")


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--out", default=os.path.join(here, "..", "..", "results", "28"))
    ap.add_argument("--mc", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=28)
    ap.add_argument("--arms", help="TSV: arm d_mlp dce_e4 dce_e16 (bf16, arm - control)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rep = []
    P = rep.append

    with open(os.path.join(a.out, "points.tsv"), "w") as f:
        f.write("id\tpackage\teval\tparams\tbits_per_param_container\tepochs\tbf16_ce\tstrict_ce\tcontainer_B\tclass\tsource\n")
        for p in POINTS:
            f.write("\t".join("" if v is None else (("%.4f" % v) if isinstance(v, float) and v < 100 else str(v)) for v in p) + "\n")

    K = k_bytes(S_MID)
    P("== Prices (s = %.3f; K = %.0f B of S per bit/token)" % (S_MID, K))
    P("award: dS <= %+d B vs shipped -> at fixed bytes dCE = %+.5f bits/token (band s 0.71-0.83: %+.5f .. %+.5f)"
      % (AWARD, AWARD / K, AWARD / k_bytes(S_HI), AWARD / k_bytes(S_LO)))
    P("beyond p2l2x20 (%+d B): %+d B -> dCE %+.5f at fixed bytes" % (P2_DS, NEED, NEED / K))
    P("exchange: 1 B of container = 2 B of S = %.4e bits/token; 100 KB container = %.5f bits/token; "
      "-0.0047 bits/token = %.1f KB of container" % (2 / K, 2e5 / K, 0.0047 * K / 2 / 1e3))
    P("a parameter at c bytes per copy must earn 2c*8/s bits of transformer-alone code:")
    for lab, c in (("growth (3.24 bits/param)", C_G / 6144), ("removal (2.94 bits/param)", C_P / 6144)):
        P("  %-28s %.2f bits/param (s %.3f); memorisation buys <= ~2 bits/param (C40 e60: 1.5-2.2)" % (lab, 2 * c * 8 / S_MID, S_MID))
    for d in (512, 768, 1280, 1536):
        dc = (C_G if d > 1024 else C_P) * (d - 1024)
        dh = max(0, (d - 1024) * SEC_PER_UNIT / 3600)
        be = -(2 * dc + KB_PER_H * dh) / K
        aw = (NEED - 2 * dc - KB_PER_H * dh) / K
        P("  d=%4d N=%.3fM  dC/copy %+9.0f B  dS(weights) %+10.0f B  time %+.2f h  break-even dCE %+.4f  award dCE %+.4f"
          % (d, n_of_d(d) / 1e6, dc, 2 * dc, dh, be, aw))
    P("break-even slope beta* (dS/dlnN = 0 at d=1024): growth %.4f, removal %.4f (s %.3f); band s: %.4f..%.4f"
      % (beta_star(S_MID, C_G), beta_star(S_MID, C_P), S_MID, beta_star(S_HI, C_P), beta_star(S_LO, C_G)))

    P("\n== Local slope evidence beta = -dCE/dlnN (bits/token per e-fold of params)")
    with open(os.path.join(a.out, "slopes.tsv"), "w") as f:
        f.write("source\tregime\tbeta\tnote\n")
        for src, reg, b, note in slope_evidence():
            f.write("%s\t%s\t%.4f\t%s\n" % (src, reg, b, note))
            P("  %-42s %-36s %.4f  %s" % (src, reg, b, note))

    P("\n== Award-capable slopes (log-linear alpha=0, r=1; optimum on each side reaches dS <= %+d B beyond p2l2x20)" % NEED)
    for r in (1.0, 0.6):
        bl = max_gain_beta(NEED, 0.0, r, side=-1)
        bh = max_gain_beta(NEED, 0.0, r, side=+1)
        P("  r=%.1f: shrinking needs beta <= %.3f; growing needs beta >= %.3f (growth ignoring time/engine limits, time charged)"
          % (r, bl, bh))

    P("\n== Deterministic optimum by scenario (alpha = curvature; dS beyond p2l2x20, time charged 85 KB/h for growth)")
    grid = []
    with open(os.path.join(a.out, "s_of_n.tsv"), "w") as f:
        ds_cols = list(range(256, 1537, 64))
        f.write("beta\talpha\tr\td_opt\tdS_opt_B\t" + "\t".join("dS_d%d" % d for d in ds_cols) + "\n")
        for beta in (0.04, 0.06, 0.08, 0.10, 0.124, 0.15, 0.168, 0.20, 0.25, 0.30):
            for alpha in (0.0, 0.34):
                for r in (0.2, 0.6, 1.0):
                    v, d = optimum(beta, alpha, r)
                    grid.append((beta, alpha, r, d, v))
                    f.write("%.3f\t%.2f\t%.1f\t%d\t%.0f\t%s\n" % (beta, alpha, r, d, v,
                            "\t".join("%.0f" % ds(dd, beta, alpha, r) for dd in ds_cols)))
    for beta, alpha, r, d, v in grid:
        if r == 1.0:
            P("  beta %.3f alpha %.2f: d* = %4d (N %.2fM, %.2fx)  dS* = %+8.0f B" % (beta, alpha, d, n_of_d(d) / 1e6, n_of_d(d) / N0, v))
    P("  QAT retention r (alpha 0): " + "; ".join("beta %.3f: r=0.2 %+.0f KB / 0.6 %+.0f KB" % (b, optimum(b, 0, 0.2)[0] / 1e3, optimum(b, 0, 0.6)[0] / 1e3)
                                                for b in (0.124, 0.168)))

    P("\n== Monte Carlo (n=%d): beta from the tie (sharing credit 1-1.19, convergence x1-1.3, transfer lognormal "
      "sigma 0.35), alpha U(0,0.5), r U(0.8,1.2), s U(0.71,0.83), unit costs +-5 %%, d <= 1440 (run time)" % a.mc)
    mc = monte_carlo(a.mc, a.seed)
    for key, lab in (("beta", "beta"), ("d", "d*"), ("ds", "dS* B"), ("ds512", "dS(512)"), ("ds768", "dS(768)"), ("ds1536", "dS(1536)")):
        xs = [m[key] for m in mc]
        P("  %-9s p5 %10.3f  p25 %10.3f  p50 %10.3f  p75 %10.3f  p95 %10.3f" % (lab, pct(xs, 5), pct(xs, 25), pct(xs, 50), pct(xs, 75), pct(xs, 95)))
    p_award = sum(1 for m in mc if m["ds"] <= NEED) / len(mc)
    p_100 = sum(1 for m in mc if m["ds"] <= -100_000) / len(mc)
    p_shrink = sum(1 for m in mc if m["d"] < 1024) / len(mc)
    p_aw_lo = sum(1 for m in mc if m["ds"] <= NEED and m["d"] < 1024) / len(mc)
    P("  P(award by resizing) = %.4f (shrinking %.4f, growing %.4f)   P(gain > 100 KB) = %.3f   P(optimum below 1024) = %.3f"
      % (p_award, p_aw_lo, p_award - p_aw_lo, p_100, p_shrink))
    json.dump(dict(n=a.mc, seed=a.seed, p_award=p_award, p_gain_100kb=p_100, p_shrink=p_shrink,
                   pct={k: [pct([m[k] for m in mc], p) for p in (5, 25, 50, 75, 95)] for k in ("beta", "d", "ds", "ds512", "ds768", "ds1536")}),
              open(os.path.join(a.out, "mc.json"), "w"), indent=1)

    P("\n== Pre-registered e16 decision lines (bf16 dCE = arm - control 1.3863909 at e16; r = 1, s = %.3f)" % S_MID)
    with open(os.path.join(a.out, "thresholds.tsv"), "w") as f:
        f.write("arm\td_mlp\tbreak_even_dCE\taward_dCE\tbeta_tie_pred_dCE\tkill_if_dCE_e16_above\tcontinue_band\taward_capable_if_below\n")
        for arm, d, mat in (("p512", 512, 1.54), ("p768", 768, 1.54), ("w1536", 1536, 2.75)):
            dc = (C_G if d > 1024 else C_P) * (d - 1024)
            dh = max(0, (d - 1024) * SEC_PER_UNIT / 3600)
            be = -(2 * dc + KB_PER_H * dh) / K
            aw = (NEED - 2 * dc - KB_PER_H * dh) / K
            pred = dce(d, 0.124, 0.0, 1.0)
            if d < 1024:
                kill, cont, awc = be, "(%.4f, %.4f]" % (be / mat, be), aw
            else:
                kill, cont, awc = be / mat, "(%.4f, %.4f]" % (aw / mat, be / mat), aw / mat
            f.write("%s\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%s\t%.4f\n" % (arm, d, be, aw, pred, kill, cont, awc))
            P("  %-6s break-even %+.4f  award %+.4f  tie-predicted %+.4f  -> kill if dCE(e16) > %+.4f; award-capable if <= %+.4f"
              % (arm, be, aw, pred, kill, awc))

    arms = []
    if a.arms and os.path.exists(a.arms):
        for line in open(a.arms):
            if line.startswith("#") or not line.strip() or line.startswith("arm\t"):
                continue
            arm, d, e4, e16 = line.split("\t")[:4]
            d, e16 = int(d), float(e16)
            dc = (C_G if d > 1024 else C_P) * (d - 1024)
            dh = max(0, (d - 1024) * SEC_PER_UNIT / 3600)
            arms.append(dict(arm=arm, d=d, dce=e16, ds_est=2 * dc + K * e16 + KB_PER_H * dh,
                             beta=-e16 / math.log(n_of_d(d) / N0)))
        P("\n== Measured arms (e16, r = 1, s = %.3f)" % S_MID)
        for x in arms:
            P("  %-6s d=%4d dCE(e16) %+.5f  beta %.4f  dS vs p2l2x20 %+.0f B  (vs shipped %+.0f)"
              % (x["arm"], x["d"], x["dce"], x["beta"], x["ds_est"], x["ds_est"] + P2_DS))
    scen = [("beta .08", 0.08, 0.0), ("beta .124 (tie)", 0.124, 0.0), ("beta .168", 0.168, 0.0), ("beta .25", 0.25, 0.0)]
    for mode in ("light", "dark"):
        svg(os.path.join(a.out, "s_of_n-%s.svg" % mode), mode, scen, arms)
    txt = "\n".join(rep) + "\n"
    open(os.path.join(a.out, "report.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
