#!/usr/bin/env python3
"""rate106.py (slot 106, J029): per-epoch matched-byte improvement rate from QAT training logs.

Per epoch e (records with epoch in (e-1, e]): step-weighted mean train loss (nats -> bits/token) and mean C1 proxy
(rate/weight_symbol_entropy_proxy_B). d = OLS slope over epochs [lo, hi] of CE_e + lam * C_e, lam = 16/(s*N).
"""
import json, math, sys, collections
import numpy as np

RUNS = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/04-qgap/full/arms"
S, N = 0.734, 487298491
LAM = 16.0 / (S * N)


def per_epoch(arm):
    acc = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0])
    for line in open("%s/%s/train/log.jsonl" % (RUNS, arm)):
        d = json.loads(line)
        if "train/loss" not in d:
            continue
        e = int(math.ceil(d["epoch"] - 1e-9))
        w = d.get("steps", 1)
        a = acc[e]
        a[0] += w * d["train/loss"] / math.log(2)
        a[1] += w * d["rate/weight_symbol_entropy_proxy_B"]
        a[2] += w
        a[3] = d["optim/lr_multiplier"]
    out = {}
    for e in sorted(acc):
        a = acc[e]
        out[e] = (a[0] / a[2], a[1] / a[2], a[3])
    return out


def slope(ep, lo, hi, key):
    xs = [e for e in ep if lo <= e <= hi]
    ys = [key(ep[e]) for e in xs]
    return float(np.polyfit(xs, ys, 1)[0]), len(xs)


arms = sys.argv[1:] or ["b80w", "p2l2x20", "l2x40", "m46wd0", "m46ctl"]
res = {}
for arm in arms:
    ep = per_epoch(arm)
    res[arm] = ep
    print("== %s (%d epochs)" % (arm, len(ep)))
    for e, (ce, c, lr) in ep.items():
        print("  e%02d CE %.5f  C1 %10.0f  M %.5f  lr_mult %.4f" % (e, ce, c, ce + LAM * c, lr))

print("\nlam = %.4g bits/token per byte (s %.3f)" % (LAM, S))
windows = [(12, 20), (14, 20), (16, 20)]
summary = {}
for arm, ep in res.items():
    last = max(ep)
    for lo, hi in windows + ([(32, 40), (21, 40)] if last >= 40 else []) + ([(2, 5)] if last == 5 else []):
        if hi > last:
            continue
        d, n = slope(ep, lo, hi, lambda v: v[0] + LAM * v[1])
        dce, _ = slope(ep, lo, hi, lambda v: v[0])
        dc, _ = slope(ep, lo, hi, lambda v: v[1])
        summary["%s e%d-e%d" % (arm, lo, hi)] = dict(d=d, dce=dce, dc=dc)
        print("%-8s e%02d-e%02d: d %+.6f /ep  (CE %+.6f, C1 %+8.0f B/ep = %+.6f)" % (arm, lo, hi, d, dce, dc, LAM * dc))
# paired differences per epoch b80w - p2l2x20
if "b80w" in res and "p2l2x20" in res:
    print("\npaired b80w - p2l2x20 per epoch (CE, C1, M):")
    for e in sorted(res["b80w"]):
        a, b = res["b80w"][e], res["p2l2x20"][e]
        print("  e%02d %+.5f %+9.0f %+.5f" % (e, a[0] - b[0], a[1] - b[1], (a[0] + LAM * a[1]) - (b[0] + LAM * b[1])))
json.dump({"lam": LAM, "summary": summary, "per_epoch": {k: {str(e): v for e, v in ep.items()} for k, ep in res.items()}},
          open("/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/106-gates/rate106.json", "w"), indent=1)
