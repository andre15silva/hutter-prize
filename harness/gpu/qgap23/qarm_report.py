#!/usr/bin/env python3
"""qarm_report.py <arm dir> [<control arm dir>]: summary of one QAT arm of slot 04 (JSON on stdout).
Slot 23 copy: for a D4-lattice arm, code_MB_pooled is the scalar pooled estimate minus the parity saving of
strict/lattice_codes.json (bake_lat.py); the scalar figure is kept as code_MB_pooled_scalar.

Training curve from train/log*.jsonl (mean training loss per epoch, C1 entropy proxy of the weight codes), the QAT-phase
evaluation rx7r runs at the end (bf16 arithmetic), the strict fp32 evaluation (strict/result.json, qeval.py: int
weights on the arm's grid, int8 activations) with the order-0 code statistics, and with a control: the deltas and the
proxy dS = 0.93 * dCE * 487,298,491 / 8 + 2 * dC (dC from the pooled order-0 code bits, an ESTIMATE until the arm is
exported to a container)."""
import glob
import json
import math
import os
import sys

N = 487298491


def arm(d):
    r = {"arm": os.path.basename(d.rstrip("/"))}
    cfg = os.path.join(d, "cfg.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg))
        r["cfg"] = {"epochs": c.get("epochs"), "lambda": c["rate_term"]["lambda"], "mixed": os.path.basename(c.get("mixed", "")),
                    "scale_steps": c.get("scale_steps")}
    ep = {}
    for f in sorted(glob.glob(os.path.join(d, "train", "log*.jsonl"))):
        for line in open(f):
            try:
                x = json.loads(line)
            except ValueError:
                continue
            e = int(math.ceil(x["epoch"] - 1e-9))
            s = ep.setdefault(e, {"loss": 0.0, "n": 0})
            s["loss"] += x["train/loss"]
            s["n"] += 1
            if "rate/weight_symbol_entropy_proxy_B" in x:
                s["c1_B"] = x["rate/weight_symbol_entropy_proxy_B"]
            s["lr"] = x.get("optim/lr_multiplier")
            s["step"] = x.get("step")
    r["curve"] = [{"epoch": e, "train_bits": s["loss"] / s["n"] / math.log(2), "c1_proxy_B": s.get("c1_B"),
                   "lr_mult": s.get("lr"), "step": s.get("step")} for e, s in sorted(ep.items())]
    tr = os.path.join(d, "train", "result.json")
    if os.path.exists(tr):
        r["qat_evals"] = json.load(open(tr)).get("evals", [])
    st = os.path.join(d, "strict", "result.json")
    if os.path.exists(st):
        s = json.load(open(st))
        e = s["evals"][-1]
        cs = s.get("codes") or {}
        r["strict"] = {"bits_per_tok": e["bits_per_tok"], "n_scored": e["n_scored"],
                       "code_MB_pooled": cs.get("code_MB_pooled"), "bits_per_weight": cs.get("bits_per_weight_pooled"),
                       "clip_frac": cs.get("clip_frac"), "frac_zero": cs.get("frac_zero")}
        lj = os.path.join(d, "strict", "lattice_codes.json")   # slot 23: parity-aware D4 code of the baked weights
        if os.path.exists(lj) and cs.get("code_MB_pooled") is not None:
            lc = json.load(open(lj))
            r["strict"]["lattice_saved_B"] = lc["saved_B"]
            r["strict"]["code_MB_pooled_scalar"] = cs["code_MB_pooled"]
            r["strict"]["code_MB_pooled"] = cs["code_MB_pooled"] - lc["saved_B"] / 1e6
    return r


a = arm(sys.argv[1])
if len(sys.argv) > 2:
    c = arm(sys.argv[2])
    if "strict" in a and "strict" in c:
        dce = a["strict"]["bits_per_tok"] - c["strict"]["bits_per_tok"]
        dc = (a["strict"]["code_MB_pooled"] - c["strict"]["code_MB_pooled"]) * 1e6
        a["vs_control"] = {"control": c["arm"], "dCE": dce, "dC_est_B": dc,
                           "dS_proxy_est": 0.93 * dce * N / 8 + 2 * dc}
print(json.dumps(a, indent=1))
