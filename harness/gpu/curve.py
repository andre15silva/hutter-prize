#!/usr/bin/env python3
"""curve.py <persistent run dir of train-a.sh>: the per-epoch curve of the recovery run as TSV on stdout.

epoch, in-sample evaluation (bits/token, bf16, where one was run; epoch 0 = the de-quantized shipped weights),
mean training loss of the epoch in bits/token (from the 16-step windows of rx7q's log*.jsonl; the mean over an
epoch of a model that is still moving, so it lags the evaluation), LR multiplier and step at the end of the epoch."""
import glob
import json
import math
import os
import sys

p = sys.argv[1]
ev = {}
s0 = os.path.join(p, "eval-bf16-start", "result.json")
if os.path.exists(s0):
    ev[0] = json.load(open(s0))["evals"][-1]["bits_per_tok"]
r = os.path.join(p, "recovery", "result.json")
if os.path.exists(r):
    for e in json.load(open(r)).get("evals", []):
        ev[int(e["epoch"])] = e["bits_per_tok"]
tr = {}
for f in sorted(glob.glob(os.path.join(p, "recovery", "log*.jsonl"))):
    for line in open(f):
        try:
            x = json.loads(line)
        except ValueError:
            continue
        e = int(math.ceil(x["epoch"] - 1e-9))          # a window ending at epoch 3.0 belongs to epoch 3
        t = tr.setdefault(e, {"l": 0.0, "n": 0, "lr": None, "step": 0})
        t["l"] += x["train/loss"] * x.get("steps", 1)
        t["n"] += x.get("steps", 1)
        if x["step"] >= t["step"]:
            t["step"], t["lr"] = x["step"], x.get("optim/lr_multiplier")
print("epoch\teval_bits_per_tok\ttrain_bits_per_tok_mean\tlr_multiplier_end\tstep_end")
for e in sorted(set(ev) | set(tr)):
    t = tr.get(e)
    print("%d\t%s\t%s\t%s\t%s" % (e, "%.6f" % ev[e] if e in ev else "", "%.6f" % (t["l"] / t["n"] / math.log(2)) if t else "",
                                  "%.5f" % t["lr"] if t and t["lr"] is not None else "", t["step"] if t else ""))
