#!/usr/bin/env python3
"""arm_curve.py <arm dir | train-a persistent dir>: per-epoch curve of one arm as TSV on stdout.

Arm dir ($HP_WORK/runs/05-growth/<tag>/<arm>): eval0/result.json (epoch 0), train/result.json (in-run evaluations),
train/log*.jsonl (rx7q windows). The train-a layout ($HP_WORK/runs/l0-train-a: eval-bf16-start/, recovery/) is
read as well, so the control (the recovery run) and an arm come out in the same format.
Columns: epoch, eval bits/token (bf16, every document of the package), mean training loss of the epoch (bits/token),
LR multiplier and step at the end of the epoch, median seconds per optimizer step of the epoch's windows.
`--json` prints {"evals": {epoch: bits}, "s_per_step": median over all windows after the first two, "n_scored": ...}."""
import glob
import json
import math
import os
import statistics
import sys


def load(p):
    if os.path.isdir(os.path.join(p, "recovery")):
        e0, tr = os.path.join(p, "eval-bf16-start", "result.json"), os.path.join(p, "recovery")
    else:
        e0, tr = os.path.join(p, "eval0", "result.json"), os.path.join(p, "train")
    ev, n_sc = {}, {}
    if os.path.exists(e0):
        r = json.load(open(e0))["evals"][-1]
        ep = os.path.join(os.path.dirname(e0), "EPOCH")   # a graft arm starts at the control's epoch, not at 0
        e = int(open(ep).read()) if os.path.exists(ep) else 0
        ev[e], n_sc[e] = r["bits_per_tok"], r.get("n_scored")
    rp = os.path.join(tr, "result.json")
    if os.path.exists(rp):
        for r in json.load(open(rp)).get("evals", []):
            ev[int(r["epoch"])] = r["bits_per_tok"]
            n_sc[int(r["epoch"])] = r.get("n_scored")
    rows, win = {}, []
    for f in sorted(glob.glob(os.path.join(tr, "log*.jsonl"))):
        for i, line in enumerate(open(f)):
            try:
                x = json.loads(line)
            except ValueError:
                continue
            e = int(math.ceil(x["epoch"] - 1e-9))
            t = rows.setdefault(e, {"l": 0.0, "n": 0, "lr": None, "step": 0, "sps": []})
            t["l"] += x["train/loss"] * x.get("steps", 1)
            t["n"] += x.get("steps", 1)
            if x.get("steps_per_s"):
                t["sps"].append(1.0 / x["steps_per_s"])
                if i >= 2:
                    win.append(1.0 / x["steps_per_s"])
            if x["step"] >= t["step"]:
                t["step"], t["lr"] = x["step"], x.get("optim/lr_multiplier")
    return ev, rows, win, n_sc


def main():
    p = sys.argv[1]
    ev, rows, win, n_sc = load(p)
    if "--json" in sys.argv:
        print(json.dumps({"evals": ev, "n_scored": n_sc, "s_per_step": statistics.median(win) if win else None}))
        return
    print("epoch\teval_bits_per_tok\ttrain_bits_per_tok_mean\tlr_multiplier_end\tstep_end\ts_per_step")
    for e in sorted(set(ev) | set(rows)):
        t = rows.get(e)
        print("%d\t%s\t%s\t%s\t%s\t%s" % (
            e, "%.6f" % ev[e] if e in ev else "", "%.6f" % (t["l"] / t["n"] / math.log(2)) if t and t["n"] else "",
            "%.5f" % t["lr"] if t and t["lr"] is not None else "", t["step"] if t else "",
            "%.3f" % statistics.median(t["sps"]) if t and t["sps"] else ""))


if __name__ == "__main__":
    main()
