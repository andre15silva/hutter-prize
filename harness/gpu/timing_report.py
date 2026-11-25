#!/usr/bin/env python3
"""timing_report.py <run dir> [<out.json>]: throughput and evaluation summary of a bring-up run directory.

Reads what the stages left behind:
  <run>/<stage>/log.jsonl            rx7q/rx7r windows ("steps", "steps_per_s") or pysrc logger steps (mfu)
  <run>/<stage>/result.json          evaluations (bits_per_tok, n_scored, eval_s), world
  <run>/logs/<stage>.log             stdout of the stage ("active parameters : X million")
  <run>/logs/<stage>.gpu.csv         nvidia-smi samples: index, memory.used MiB, utilization %
One optimizer batch is TFT_OPTIMIZER_BATCH_TOKENS = 1,048,576 positions = 8 micro-batches of 131,072 positions
(padding included).  Reported per phase: seconds per optimizer step (median of the windows after the first
two), GPU-seconds per micro-batch, positions/s per GPU, peak GPU memory, and the predicted GPU-hours per epoch
of the full package (upstream: 544.7 optimizer steps = 4,357 micro-batches per epoch, chain/results/qat.json).
"""
import glob
import json
import os
import re
import statistics
import sys

run = sys.argv[1]
OPT, MICRO = 1048576, int(os.environ.get("TFT_MICRO_BATCH_TOKENS", "131072"))
MB_PER_STEP = OPT // MICRO
FULL_STEPS_PER_EPOCH = 34860 / 64.0
out = {"run": run, "stages": {}}


def jl(p):
    rows = []
    for line in open(p):
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows


def gpu_mem(stage):
    p = os.path.join(run, "logs", stage + ".gpu.csv")
    peak, util = {}, {}
    if os.path.exists(p):
        for line in open(p):
            f = [x.strip() for x in line.split(",")]
            try:
                i, m, u = int(f[0]), int(f[1].split()[0]), int(f[2].split()[0])
            except (ValueError, IndexError):
                continue
            peak[i] = max(peak.get(i, 0), m)
            util.setdefault(i, []).append(u)
    return ({str(i): v for i, v in sorted(peak.items())},
            {str(i): round(statistics.mean(v), 1) for i, v in sorted(util.items()) if v})


for d in sorted(glob.glob(os.path.join(run, "*", ""))):
    stage = os.path.basename(d.rstrip("/"))
    if stage in ("logs", "pkg", "cfg"):
        continue
    s = {}
    rp = os.path.join(d, "result.json")
    world = 1
    if os.path.exists(rp):
        r = json.load(open(rp))
        world = int(r.get("world", 1))
        s["world"] = world
        s["params"] = r.get("params")
        s["evals"] = [{k: e.get(k) for k in ("epoch", "tag", "bits_per_tok", "nats_per_tok", "n_scored", "eval_s")}
                      for e in r.get("evals", [])]
        if "train_s" in r:
            s["train_s"] = r["train_s"]
    logs = sorted(glob.glob(os.path.join(d, "log*.jsonl")))
    rows = [x for p in logs for x in jl(p)]
    sec_step = None
    if rows and "steps_per_s" in rows[0]:
        w = [1.0 / x["steps_per_s"] for x in rows if x.get("steps", 0) >= 4 and x.get("steps_per_s", 0) > 0]
        s["windows_s_per_step"] = [round(x, 3) for x in w]
        use = w[2:] if len(w) >= 4 else w[-1:]
        if use:
            sec_step = statistics.median(use)
        s["last_train_loss_nats"] = rows[-1].get("train/loss")
    elif rows and "perf/train_mfu_teraflops" in rows[0]:
        na = None
        lp = os.path.join(run, "logs", stage + ".log")
        if os.path.exists(lp):
            m = re.search(r"active parameters : ([0-9.]+) million", open(lp, errors="replace").read())
            if m:
                na = float(m.group(1)) * 1e6
        if na:
            # mfu = 6 * n_active * n_tokens / dt / 1e12 with n_tokens = positions of the step over all ranks
            dts = [6.0 * na * OPT / (x["perf/train_mfu_teraflops"] * 1e12) for x in rows
                   if x.get("perf/train_mfu_teraflops", 0) > 0]
            s["steps_logged"] = len(dts)
            s["s_per_step_all"] = [round(x, 2) for x in dts]
            use = dts[2:] if len(dts) >= 4 else dts[-1:]
            if use:
                sec_step = statistics.median(use)
        s["last_train_loss_nats"] = rows[-1].get("train/loss")
    if sec_step:
        gpu_s_mb = sec_step * world / MB_PER_STEP
        s.update(s_per_optimizer_step=round(sec_step, 3), gpu_s_per_micro_batch=round(gpu_s_mb, 4),
                 positions_per_s_per_gpu=round(MICRO / gpu_s_mb),
                 predicted_full_epoch_gpu_hours=round(FULL_STEPS_PER_EPOCH * MB_PER_STEP * gpu_s_mb / 3600, 3),
                 predicted_full_epoch_minutes_4gpu=round(FULL_STEPS_PER_EPOCH * MB_PER_STEP * gpu_s_mb / 4 / 60, 2))
    s["gpu_peak_mem_mib"], s["gpu_mean_util_pct"] = gpu_mem(stage)
    rc = os.path.join(run, "logs", stage + ".rc")
    if os.path.exists(rc):
        s["exit"] = open(rc).read().strip()
    out["stages"][stage] = s

txt = json.dumps(out, indent=1)
print(txt)
if len(sys.argv) > 2:
    open(sys.argv[2], "w").write(txt + "\n")
