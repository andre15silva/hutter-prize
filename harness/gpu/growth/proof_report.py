#!/usr/bin/env python3
"""proof_report.py <proof run dir>: summary of proof.sh as JSON on stdout.

function_preservation: bits/token of each widened state minus the parent's, same phase, same job (bf16 and strict fp32);
posthoc_prune: the pruned states without fine-tuning; density: fisher_units.py summary; throughput: s per optimizer
step by width (timing.json of harness/gpu/timing_report.py) and the ratio to d_mlp 1024."""
import glob
import json
import os
import sys

run = sys.argv[1]
ev = {}
for p in glob.glob(os.path.join(run, "eval-*", "result.json")):
    try:
        e = json.load(open(p))["evals"][-1]
        ev[os.path.basename(os.path.dirname(p))] = {"bits_per_tok": e["bits_per_tok"], "n_scored": e["n_scored"],
                                                    "eval_s": e.get("eval_s"), "params": json.load(open(p)).get("params")}
    except Exception as x:  # noqa: BLE001
        ev[os.path.basename(os.path.dirname(p))] = {"error": repr(x)}
out = {"run": run, "evals": ev, "function_preservation": {}, "posthoc_prune": {}}


def d(a, b):
    try:
        return ev[a]["bits_per_tok"] - ev[b]["bits_per_tok"]
    except KeyError:
        return None


for w in ("1280", "1536"):
    out["function_preservation"]["bf16_w" + w] = d("eval-bf16-" + w, "eval-bf16-1024")
out["function_preservation"]["strict_w1536"] = d("eval-strict-1536", "eval-strict-1024")
for p in ("768", "896"):
    out["posthoc_prune"]["bf16_p" + p] = d("eval-bf16-p" + p, "eval-bf16-1024")
fj = os.path.join(run, "fisher.npz.json")
if os.path.exists(fj):
    f = json.load(open(fj))
    out["density"] = {k: v for k, v in f.items() if k != "layers"}
    out["density"]["per_layer_int8"] = {l: round(v.get("density_int8", float("nan")), 4) for l, v in f["layers"].items()}
    out["density"]["per_layer_relu"] = {l: round(v["density_relu"], 4) for l, v in f["layers"].items()}
    out["density"]["dead_units_relu"] = {l: v["dead_units_relu"] for l, v in f["layers"].items()}
for m in ("768", "896"):
    mj = os.path.join(run, "init", "p%s_bf16.tch.json" % m)
    if os.path.exists(mj):
        pl = json.load(open(mj))["per_layer"]
        out["posthoc_prune"]["saliency_removed_frac_p" + m] = {l: round(v["saliency_removed_frac"], 4) for l, v in pl.items()}
tj = os.path.join(run, "timing.json")
if os.path.exists(tj):
    st = json.load(open(tj)).get("stages", {})
    th = {}
    for k, v in st.items():
        if k.startswith("time-") and v.get("s_per_optimizer_step"):
            th[k] = {"s_per_optimizer_step": v["s_per_optimizer_step"], "gpu_peak_mem_mib": v.get("gpu_peak_mem_mib"),
                     "params": v.get("params")}
    base = th.get("time-bf16-1024", {}).get("s_per_optimizer_step")
    for k, v in th.items():
        if base:
            v["ratio_to_1024"] = v["s_per_optimizer_step"] / base
    out["throughput"] = th
print(json.dumps(out, indent=1))
