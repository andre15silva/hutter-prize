#!/usr/bin/env python3
"""exchange.py --control <dir> --arm <dir> [--arm <dir> ...] [options]: the transformer's exchange rate from matched arms.

<dir> = an arm directory of arm.sh ($HP_WORK/runs/05-growth/<tag>/<arm>) or the train-a persistent directory
($HP_WORK/runs/l0-train-a, the recovery run = the control). Widths come from <dir>/cfg.json (train-a: recovery/cfg.json).

For each arm, at every epoch where both have an in-run evaluation (bf16, every document of the package):
  dCE      = bits/token(arm) - bits/token(control)
  dS_CE    = 0.93 * dCE * 487,298,491 / 8            (beehive's proxy slope; full-stream N even on C40 -> flagged)
  dC       = 16 layers * du * (384 weights * B bits / 8 + 2 B bf16 scale of the up row)   per container copy,
             B = 3.20 bits/weight = order-0 entropy of the shipped MLP int4 codes (measured on strict.tch, slot 05 notes)
  dS_net   = dS_CE + 2 * dC
  dh       = T_up * (du / d_ctl) + T_down * (nnz_arm / nnz_ctl - 1)
             T_up = 6.9 h (dense up projection + relu^2 quantisation, cost ~ d_mlp), T_down = 2.6 h (sparse down
             projection, cost ~ active units per row): 45.0 % and 17.2 % of the 15.3 h of int8 x int4 matmuls (slot 02 perf,
             job 18344740), split by the transformer's own rdtsc site profile (job 18344878: mlp up+relu2q 18.6 %,
             mlp down spmv 7.1 %, all matmul sites 41.3 % of instrumented time). nnz ratio from <dir>/final_density.npz.json
             when both arms have one (int8 density, else relu), otherwise d_arm/d_ctl.
  V        = -dS_net / dh   bytes of S per CPU-hour: what an hour of MLP width buys (growth) or what the removed hours were
             buying (pruning). Compare with ~150 KB/h of the context-model bank (slot 02): V > 150 KB/h -> move hours
             into the transformer; V < 150 KB/h -> move them out. dS_net < 0 with dh < 0: shrinking pays outright.
  break-even dCE: the dCE at which V = --cm-rate.
Uncertainty (Monte Carlo, --mc samples): dCE ~ N(dCE, --sigma-ce) (run-to-run noise of a matched pair; default 3e-4
bits/token until a replicate control calibrates it), T_up/T_down x N(1, --time-rel) (default 0.2: attribution of the
layers 12-15 block path, load, IPC), B ~ N(3.20, 0.15). Not included and flagged: bf16 -> int4/QAT transfer of dCE, the
size term making new weights cheaper than B, C40 -> full-stream extrapolation, fine-tune length (curve slope reported).
"""
import argparse
import json
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import arm_curve  # noqa: E402

N_SCORED = 487298491
SLOPE = 0.93
N_LAYERS = 16
D_MODEL = 192


def width(d):
    for p in (os.path.join(d, "cfg.json"), os.path.join(d, "recovery", "cfg.json")):
        if os.path.exists(p):
            return int(json.load(open(p))["overrides"]["d_mlp"])
    raise SystemExit("no cfg.json in " + d)


def nnz(d):
    p = os.path.join(d, "final_density.npz.json")
    if not os.path.exists(p):
        return None
    j = json.load(open(p))
    key = "density_int8" if all("density_int8" in v for v in j["layers"].values()) else "density_relu"
    return sum(v[key] for v in j["layers"].values()) * j["d_mlp"], key


def evaluate(dce, du, d_ctl, nnz_ratio, a, B, t_up, t_down):
    dC = N_LAYERS * du * (2 * D_MODEL * B / 8.0 + 2.0)
    dS_ce = SLOPE * dce * N_SCORED / 8.0
    dS = dS_ce + 2 * dC
    dh = t_up * du / d_ctl + t_down * (nnz_ratio - 1.0)
    V = -dS / dh if dh else float("nan")
    be = -(2 * dC + a.cm_rate * 1e3 * dh) / (SLOPE * N_SCORED / 8.0)
    return {"dC_per_copy": dC, "dS_CE": dS_ce, "dS_weights": 2 * dC, "dS_net": dS, "dh": dh, "V_KB_per_h": V / 1e3,
            "breakeven_dCE": be}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--control", required=True)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--epoch", type=int, help="epoch for the headline (default: last common)")
    ap.add_argument("--bits-per-weight", type=float, default=3.20)
    ap.add_argument("--t-up", type=float, default=6.9)
    ap.add_argument("--t-down", type=float, default=2.6)
    ap.add_argument("--time-rel", type=float, default=0.2)
    ap.add_argument("--sigma-ce", type=float, default=3e-4)
    ap.add_argument("--cm-rate", type=float, default=150.0, help="KB of S per CPU-hour of the context-model bank")
    ap.add_argument("--mc", type=int, default=20000)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cev, _, cwin, cn = arm_curve.load(a.control)
    d_ctl = width(a.control)
    c_nnz = nnz(a.control)
    res = {"control": a.control, "d_ctl": d_ctl, "assumptions": {k: getattr(a, k) for k in
           ("bits_per_weight", "t_up", "t_down", "time_rel", "sigma_ce", "cm_rate")}, "arms": []}
    for arm in a.arm:
        aev, _, awin, an = arm_curve.load(arm)
        d_arm = width(arm)
        du = d_arm - d_ctl
        a_nnz = nnz(arm)
        if c_nnz and a_nnz:
            nr, nsrc = a_nnz[0] / c_nnz[0], "measured " + a_nnz[1]
        else:
            nr, nsrc = d_arm / d_ctl, "assumed = width ratio"
        common = sorted(set(cev) & set(aev))
        per_epoch = {e: aev[e] - cev[e] for e in common}
        e_h = a.epoch if a.epoch is not None else (max(common) if common else None)
        r = {"arm": arm, "d_arm": d_arm, "du": du, "nnz_ratio": nr, "nnz_source": nsrc,
             "n_scored": an.get(e_h), "c40_flag": (an.get(e_h) or 0) < 4e8,
             "dCE_by_epoch": per_epoch, "s_per_step_arm": statistics.median(awin) if awin else None,
             "s_per_step_ctl": statistics.median(cwin) if cwin else None}
        if r["s_per_step_arm"] and r["s_per_step_ctl"]:
            r["train_cost_ratio"] = r["s_per_step_arm"] / r["s_per_step_ctl"]
        if e_h is not None and e_h in per_epoch:
            dce = per_epoch[e_h]
            r["epoch"] = e_h
            r["dCE"] = dce
            r["dCE_rel"] = dce / cev[e_h]
            r["point"] = evaluate(dce, du, d_ctl, nr, a, a.bits_per_weight, a.t_up, a.t_down)
            # slope of dCE over the last two common evaluations (is the arm still separating?)
            if len(common) >= 2:
                e1, e2 = common[-2], common[-1]
                r["dCE_slope_per_epoch_last"] = (per_epoch[e2] - per_epoch[e1]) / (e2 - e1)
            rnd = random.Random(5)
            Vs, Ss, Hs = [], [], []
            for _ in range(a.mc):
                f = rnd.gauss(1, a.time_rel)
                g = rnd.gauss(1, a.time_rel)
                p = evaluate(rnd.gauss(dce, a.sigma_ce), du, d_ctl, nr, a, rnd.gauss(a.bits_per_weight, 0.15),
                             a.t_up * max(f, 0.05), a.t_down * max(g, 0.05))
                Vs.append(p["V_KB_per_h"]); Ss.append(p["dS_net"]); Hs.append(p["dh"])
            q = lambda xs, k: sorted(xs)[int(k * (len(xs) - 1))]  # noqa: E731
            r["mc"] = {"V_KB_per_h_p10_p50_p90": [q(Vs, .1), q(Vs, .5), q(Vs, .9)],
                       "dS_net_p10_p50_p90": [q(Ss, .1), q(Ss, .5), q(Ss, .9)],
                       "dh_p10_p50_p90": [q(Hs, .1), q(Hs, .5), q(Hs, .9)],
                       "P_V_above_cm_rate": sum(v > a.cm_rate for v in Vs) / len(Vs),
                       # growth pays when its hours buy more than the context models' (V > cm); pruning pays when the
                       # hours it removes bought less (V < cm; V < 0 = it saves bytes outright)
                       "P_change_pays": sum((v > a.cm_rate) if du > 0 else (v < a.cm_rate) for v in Vs) / len(Vs)}
        res["arms"].append(r)
    if a.json:
        print(json.dumps(res, indent=1))
        return
    print("control %s (d_mlp %d)" % (a.control, d_ctl))
    for r in res["arms"]:
        print("\narm %s: d_mlp %d (du %+d), nnz ratio %.3f (%s)%s" % (r["arm"], r["d_arm"], r["du"], r["nnz_ratio"], r["nnz_source"],
              "  [C40 PILOT: dCE is not full-stream]" if r["c40_flag"] else ""))
        print("  epoch  dCE[bits/tok]")
        for e, v in sorted(r["dCE_by_epoch"].items()):
            print("  %5d  %+.6f" % (e, v))
        if "point" in r:
            p = r["point"]
            print("  at epoch %d: dCE %+.5f (%+.3f %%), dS_CE %+.0f B, weights 2x%+.0f B, dS_net %+.0f B, dh %+.2f h" % (
                r["epoch"], r["dCE"], 100 * r["dCE_rel"], p["dS_CE"], p["dC_per_copy"], p["dS_net"], p["dh"]))
            print("  V = %.0f KB of S per CPU-hour (MC p10/p50/p90 %s); P(this change pays against %.0f KB/h) = %.2f;"
                  " break-even dCE %+.5f" % (p["V_KB_per_h"], ["%.0f" % x for x in r["mc"]["V_KB_per_h_p10_p50_p90"]],
                                            a.cm_rate, r["mc"]["P_change_pays"], p["breakeven_dCE"]))
            if "dCE_slope_per_epoch_last" in r:
                print("  dCE slope over the last two evaluations: %+.2e bits/token per epoch" % r["dCE_slope_per_epoch_last"])
        if r.get("train_cost_ratio"):
            print("  training cost ratio (s/step arm / control): %.3f" % r["train_cost_ratio"])


if __name__ == "__main__":
    main()
