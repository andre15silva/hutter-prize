#!/bin/bash
# Slot 01, D3: the 4-GPU, 24 h slot on the FULL package. Bound to $HP_WORK/gpu-queue/train-a.sh.
#
# Stage 1 (acceptance test of the whole L0 pipeline; nothing else runs if it fails):
#   selftest      as in bringup.sh (host first, the build container as the fallback)
#   stage         package -> node-local NVMe (/scratch/local), one flat directory, parallel copy, time measured.
#                 Why not /dev/shm: 203 GB of priors + 7 GB of rows in tmpfs are unreclaimable memory inside the
#                 job's cgroup (4 x 128 GB); on NVMe the same bytes end up in the page cache after the first pass
#                 (reclaimable), so later epochs read from RAM as well and nothing can be OOM-killed for it.
#   sha (background)  sha256 of the local copies against upstream's published package checksums (also warms
#                 the page cache); informational, reported in $OUT/package_sha.txt
#   eval-strict   upstream rx3a.py, phase fp32, 0 epochs, 4 ranks: strict deployed-form evaluation of the shipped
#                 container. ACCEPTANCE: |bits/token - 1.40507| <= 0.001 AND scored positions == 487,298,491.
#                 On failure: $OUT/ACCEPTANCE_FAILED.json, diagnostics (eval-bf16, package checksums), exit 3.
# Stage 2 (only after a passed acceptance): our own full-precision parent
#   eval-bf16     the de-quantized shipped weights in the bf16-phase model: point 0 of the curve
#   calibrate     rx7q.py, the recovery configuration, stopped after $N_CAL optimizer steps: seconds per step
#   recovery      rx7q.py with upstream's chain/01_b1_bf16.json (lr 5e-4, multiplier 0.1 -> 1 over the first 2 %,
#                 cosine to 0.025, fresh optimizer moments, compiled, fastmuon), start = de-quantized shipped
#                 weights. EPOCHS = what fits the remaining time with margin (at most $MAX_EPOCHS; upstream's b1 had 100), fixed
#                 at the first launch ($RUNP/recovery/EPOCHS) because the plan is part of the resume signature.
#                 State every epoch, milestone every 10, full evaluations at EVAL_EPOCHS and at the end.
#                 Resumable: starting this script again (same or a later job) continues from the last state.
#                 A watchdog writes $RUNP/recovery/STOP before the time limit: rx7q then saves and exits at the
#                 next epoch boundary.
#   curve         $OUT/curve.tsv: evaluation and mean training loss per epoch
# Knobs without editing this file: $HP_WORK/gpu-queue/train-a.env is sourced if it exists
#   (HP_EPOCHS=<n> fixes the plan, HP_SKIP_TRAIN=1 stops after stage 1, NGPU, HP_PKG_ROOT, HP_SLOT_HOURS,
#    HP_ACCEPTED=<earlier strict result.json>, HP_SKIP_SHA=1, HP_EVAL_EPOCHS="[..]", HP_IDLE_MIN for the stall guard).
set -x
set -uo pipefail
HPG="${HPG:-/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/01-l0/harness/gpu}"
source "$HPG/train_env.sh"
[ -s "$HP_WORK/gpu-queue/train-a.env" ] && source "$HP_WORK/gpu-queue/train-a.env"
JOB="${SLURM_JOB_ID:-manual$$}"
RUNP="$HP_WORK/runs/l0-train-a"            # persistent across jobs (the recovery run lives here)
RUN="$RUNP/$JOB"; OUT="$RUNP"
PKGROOT="${HP_PKG_ROOT:-$HP_WORK/pkg/neif2-full}"
STATE="${HP_STATE:-$HP_TRAIN/state/neif2-shipped}"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
N_CAL="${N_CAL:-96}"; MAX_EPOCHS="${MAX_EPOCHS:-150}"
SFX="${HP_IN_CONTAINER:+-container}"
T_START=$(date +%s)
mkdir -p "$RUN/logs" "$RUN/cfg"
date -u +%FT%TZ; hostname; nvidia-smi
LOCAL="/scratch/local/hp-l0-$JOB"
mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-l0-$JOB"; mkdir -p "$LOCAL"; }
export HP_CACHE_DIR="$LOCAL/cache$SFX"
hp_train_env "$LOCAL/pkg"

# end of the allocation (epoch seconds): Slurm's own end time, else start + HP_SLOT_HOURS
T_END=""
if [ -n "${SLURM_JOB_ID:-}" ] && command -v squeue >/dev/null 2>&1; then
  E="$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null | head -1)"
  [ -n "$E" ] && T_END="$(date -d "$E" +%s 2>/dev/null || true)"
fi
[ -n "${HP_T_END:-}" ] && T_END="$HP_T_END"
[ -n "$T_END" ] || T_END=$(( T_START + ${HP_SLOT_HOURS:-24} * 3600 ))
echo "allocation ends $(date -u -d "@$T_END" +%FT%TZ): $(( (T_END - T_START) / 60 )) min from now"
left() { echo $(( T_END - $(date +%s) )); }

# Stall guard (job 18345877 lost ~4 GPU-h: rank 0 sat at 0 % while ranks 1-3 waited in all_reduce).
# During a stage, if some GPU reads 0 % for IDLE_MIN minutes while another GPU is busy (>= 50 %), every Python
# process of the stage gets SIGUSR1 (stack dump into the stage log via $HP_WORK/debug/fh2/sitecustomize.py),
# then the stage is killed; the resume loop of the recovery stage retries from the last saved epoch.
IDLE_MIN="${HP_IDLE_MIN:-12}"
export PYTHONPATH="$HP_WORK/debug/fh2${PYTHONPATH:+:$PYTHONPATH}"
descendants() {   # all descendant pids of $1 (not $1 itself)
  local c; for c in $(ps -o pid= --ppid "$1" 2>/dev/null); do echo "$c"; descendants "$c"; done
}
stall_guard() {   # stall_guard <gpu.csv> <pid of the stage command>
  local csv=$1 pid=$2 n=0 need=$(( IDLE_MIN * 6 ))
  while kill -0 "$pid" 2>/dev/null; do
    sleep 10
    # last sample of each GPU: lopsided = at least one idle GPU and at least one busy GPU
    if [ "$NGPU" -gt 1 ] && tail -n "$NGPU" "$csv" 2>/dev/null | awk -F', *' '$3==0{i++} $3>=50{b++} END{exit !(i>0 && b>0)}'; then
      n=$(( n + 1 ))
    else
      n=0
    fi
    if [ "$n" -ge "$need" ]; then
      echo "STALL: lopsided GPU utilisation for $IDLE_MIN min: dumping stacks and killing the stage" | tee -a "$RUN/stages.txt"
      local tree; tree="$(descendants "$pid")"
      [ -n "$tree" ] || return
      # SIGUSR1 only to python processes (they dump stacks via fh2); for bash/timeout it would be fatal
      kill -USR1 $(ps -o pid=,comm= -p $(echo $tree | tr ' ' ,) | awk '$2 ~ /^python/ {print $1}') 2>/dev/null; sleep 20
      kill -TERM $tree 2>/dev/null; sleep 60; kill -KILL $(descendants "$pid") 2>/dev/null
      return
    fi
  done
}
stage() {   # stage <name> <timeout> <command ...>
  local name=$1 tmo=$2 rc t0 smi pid sg; shift 2
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 10 \
    > "$RUN/logs/$name.gpu.csv" 2>/dev/null & smi=$!
  t0=$(date +%s)
  timeout --signal=TERM --kill-after=120 "$tmo" "$@" > "$RUN/logs/$name.log" 2>&1 & pid=$!
  stall_guard "$RUN/logs/$name.gpu.csv" "$pid" & sg=$!
  wait "$pid"; rc=$?
  kill "$sg" "$smi" 2>/dev/null; wait "$sg" "$smi" 2>/dev/null
  echo "$rc" > "$RUN/logs/$name.rc"
  echo "STAGE $name exit=$rc wall_s=$(( $(date +%s) - t0 )) $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
  tail -n 12 "$RUN/logs/$name.log"
  return $rc
}
cfg() { "$HP_PY" "$HPG/mkcfg.py" "$HP_T3/chain/$1" "$2" "$3"; }
jget() { "$HP_PY" -c 'import json,sys; d=json.load(open(sys.argv[1]))
for k in sys.argv[2].split("."): d = d[int(k)] if k.lstrip("-").isdigit() else d[k]
print(d)' "$1" "$2"; }

# ---- selftest; the container is the fallback
if [ -z "${HP_IN_CONTAINER:-}" ]; then
  trap 'rm -rf "$LOCAL"' EXIT
  cat "$HPG/../VERSION" "$HP_TRAIN/TREE_SHA256" "$HP_TRAIN/UPSTREAM_COMMIT" 2>/dev/null
  if ! stage selftest 20m "$HP_PY" "$HPG/gpu_selftest.py"; then
    echo "host selftest failed: trying the build container" | tee -a "$RUN/stages.txt"
    apptainer exec --nv --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B /scratch/local \
      --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}" --env "SLURM_JOB_ID=$JOB" --env HP_IN_CONTAINER=1 \
      --env "HPG=$HPG" --env "HP_PKG_ROOT=$PKGROOT" --env "HP_STATE=$STATE" --env "NGPU=$NGPU" --env "HP_T_END=$T_END" \
      "$HP_SIF" bash "$HPG/train-a.sh"
    RC=$?
    [ $RC -ne 99 ] && exit $RC
    echo "selftest failed on the host AND in the container: stopping (nothing useful can run)" | tee -a "$RUN/stages.txt"
    exit 4
  fi
else
  stage selftest-container 20m "$HP_PY" "$HPG/gpu_selftest.py" || exit 99
  echo "running inside the build container" | tee -a "$RUN/stages.txt"
fi

# =========================== stage 1: data placement and the acceptance evaluation ===========================
df -h "$LOCAL" /dev/shm | cat; free -g | sed -n 2p
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file: not built" | tee -a "$RUN/stages.txt"; exit 5; }
STAGE_STREAMS=12 stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
ls -laL "$LOCAL/pkg"; cat "$LOCAL/pkg/STAGED"
stage pkgstats 15m "$HP_PY" "$HPG/pkg_stats.py" "$LOCAL/pkg"
# upstream's published checksums of the package (training/README.md section 4); background, informational.
# HP_SKIP_SHA=1 skips it (the package was verified once, board/log.md 2026-11-18; it competes for I/O with stage 1).
if [ -n "${HP_SKIP_SHA:-}" ]; then echo "sha skipped (HP_SKIP_SHA)" > "$OUT/package_sha-$JOB.txt"; true & else
( cd "$LOCAL/pkg" && {
    echo "f76f5e5df2a8c991256c75e0dbf63df7d4dc6a1cdcb71a9996179e088f583d9f  zeilen.dump"
    echo "721ad4f3f8a0a7957598cbc62b8ef495e9c620652486123757975b73274568bd  ppmd-bytes.uint8"
    echo "ceb297e328d9af5daa72f47b750267b1c1978e8d382d1d254692fe2dc31cbafc  z3-prior0.float16"
    echo "dc71f3113288cb9aff95adb0cf4f10af353b11888618df7ff187b360f57cbb0a  ppmd-probs.float16"
  } | nice sha256sum -c - > "$OUT/package_sha-$JOB.txt" 2>&1; cp "$OUT/package_sha-$JOB.txt" "$OUT/package_sha.txt" ) &
fi
SHA_PID=$!

if [ ! -s "$STATE/strict.tch" ] || [ ! -s "$STATE/warm_bf16.tch" ]; then
  STATE="$RUN/state"
  stage convert 40m bash "$HPG/convert_weights.sh" "$HP_BASE_CONTAINER" "$STATE" --warm || exit 6
fi
EV='c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["init_strict"]=True; '
cfg 00_start_arch.json "$RUN/cfg/eval-strict.json" "$EV"'c["name"]="eval_strict"; c["phase"]="fp32"; c["init"]="'"$STATE"'/strict.tch"; c["out"]="'"$RUN"'/eval-strict"'
# HP_ACCEPTED=<result.json of an earlier strict evaluation of the same container on the same package> reuses it
if [ -n "${HP_ACCEPTED:-}" ] && [ -s "$HP_ACCEPTED" ]; then
  mkdir -p "$RUN/eval-strict"; cp "$HP_ACCEPTED" "$RUN/eval-strict/result.json"
  echo "eval-strict reused from $HP_ACCEPTED" | tee -a "$RUN/stages.txt"
else
  stage eval-strict 90m bash "$HPG/trun.sh" "$NGPU" rx3a.py "$RUN/cfg/eval-strict.json"
fi
ACC="$("$HP_PY" - "$RUN/eval-strict/result.json" "$OUT/acceptance-$JOB.json" <<'PY'
import json, os, sys
E = os.environ
res = {"expected_bits_per_tok": float(E["HP_BASE_BITS"]), "expected_n_scored": int(E["HP_BASE_NSCORED"]), "tolerance": 0.001}
try:
    r = json.load(open(sys.argv[1]))["evals"][-1]
    res.update(bits_per_tok=r["bits_per_tok"], n_scored=r["n_scored"], eval_s=r.get("eval_s"),
               d_bits=r["bits_per_tok"] - res["expected_bits_per_tok"])
    res["pass"] = abs(res["d_bits"]) <= res["tolerance"] and r["n_scored"] == res["expected_n_scored"]
except Exception as e:  # noqa: BLE001
    res.update(error=repr(e)); res["pass"] = False
json.dump(res, open(sys.argv[2], "w"), indent=1)
print("PASS" if res["pass"] else "FAIL")
PY
)"
cat "$OUT/acceptance-$JOB.json"; echo "ACCEPTANCE $ACC" | tee -a "$RUN/stages.txt"
cfg 00_start_arch.json "$RUN/cfg/eval-bf16.json" "$EV"'c["name"]="eval_bf16"; c["phase"]="bf16"; c["init"]="'"$STATE"'/warm_bf16.tch"; c["out"]="'"$RUN"'/eval-bf16"'
if [ "$ACC" != PASS ]; then
  # write down what differs, cheaply, and stop: the slot is not burnt on a pipeline that does not reproduce
  cp "$OUT/acceptance-$JOB.json" "$OUT/ACCEPTANCE_FAILED.json"
  stage eval-bf16 40m bash "$HPG/trun.sh" "$NGPU" rx3a.py "$RUN/cfg/eval-bf16.json"
  wait "$SHA_PID"; cat "$OUT/package_sha.txt"
  cat "$PKGROOT/pkg/MANIFEST.json" 2>/dev/null | head -c 3000
  "$HP_PY" "$HPG/timing_report.py" "$RUN" "$OUT/summary-$JOB.json" > "$RUN/logs/report.log" 2>&1
  cat "$RUN/stages.txt"
  exit 3
fi
cp "$OUT/acceptance-$JOB.json" "$OUT/ACCEPTANCE_PASSED.json"
# the measured baseline of this package for harness/gpu/eval_container.sh
mkdir -p "$HP_TRAIN/baselines"
"$HP_PY" - "$RUN/eval-strict/result.json" "$LOCAL/pkg" "$HP_TRAIN/baselines" <<'PY'
import json, os, sys
r = json.load(open(sys.argv[1]))["evals"][-1]
n = os.path.getsize(os.path.join(sys.argv[2], "ppmd-bytes.uint8"))
E = os.environ
json.dump({"weights": E["HP_BASE_CONTAINER"], "weights_sha256": E["HP_BASE_CONTAINER_SHA256"], "kind": "container",
           "phase": "fp32", "bits_per_tok": r["bits_per_tok"], "nats_per_tok": r["nats_per_tok"], "n_scored": r["n_scored"],
           "eval_s": r.get("eval_s"), "package_n_tokens": n, "container_bytes": int(E["HP_BASE_CONTAINER_BYTES"]),
           "source": sys.argv[1]}, open(os.path.join(sys.argv[3], "%d.json" % n), "w"), indent=1)
PY
[ -n "${HP_SKIP_TRAIN:-}" ] && { echo "HP_SKIP_TRAIN set: stopping after stage 1" | tee -a "$RUN/stages.txt"; exit 0; }

# =========================== stage 2: bf16 recovery run from the shipped weights ===========================
REC="$RUNP/recovery"; mkdir -p "$REC"
[ -s "$RUNP/eval-bf16-start/result.json" ] || { stage eval-bf16 40m bash "$HPG/trun.sh" "$NGPU" rx3a.py "$RUN/cfg/eval-bf16.json" \
  && mkdir -p "$RUNP/eval-bf16-start" && cp "$RUN/eval-bf16/result.json" "$RUNP/eval-bf16-start/"; }
EVAL_S=$(jget "$RUNP/eval-bf16-start/result.json" evals.-1.eval_s 2>/dev/null | cut -d. -f1); EVAL_S="${EVAL_S:-600}"

REC_EDIT='c["name"]="neif2_recovery_bf16"; c["init"]="'"$STATE"'/warm_bf16.tch"; c["out"]="'"$REC"'"; c["keep_every"]=10; c["state_every"]=1; '
if [ ! -s "$REC/EPOCHS" ]; then
  if [ -n "${HP_EPOCHS:-}" ]; then
    echo "$HP_EPOCHS" > "$REC/EPOCHS"; echo "plan fixed by HP_EPOCHS=$HP_EPOCHS" | tee -a "$RUN/stages.txt"
  else
    cfg 01_b1_bf16.json "$RUN/cfg/calibrate.json" "$REC_EDIT"'c["out"]="'"$RUN"'/calibrate"; c["epochs"]='"$MAX_EPOCHS"'; c["stop_step"]='"$N_CAL"'; c["state_every"]=0'
    stage calibrate 60m bash "$HPG/trun.sh" "$NGPU" rx7q.py "$RUN/cfg/calibrate.json"
    "$HP_PY" "$HPG/timing_report.py" "$RUN" "$RUN/calibration.json" > /dev/null 2>&1
    EP="$("$HP_PY" - "$RUN/calibration.json" "$RUN/logs/calibrate.log" "$(left)" "$EVAL_S" "$MAX_EPOCHS" <<'PY'
import json, re, sys
cal, log, left, eval_s, max_ep = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
s = json.load(open(cal))["stages"]["calibrate"]["s_per_optimizer_step"]
m = re.search(r"loader for (\d+) epochs: (\d+) batches", open(log, errors="replace").read())
steps = int(m.group(2)) / int(m.group(1))
epoch_s = steps * s * 1.05 + 30            # 5 % slack on the step time, 30 s per epoch for the state save
# reserve: final evaluation + compile of the real run + up to 15 curve evaluations + 45 min margin
budget = left - (eval_s + 900 + 15 * eval_s + 2700)
ep = max(0, min(max_ep, int(budget // epoch_s)))
sys.stderr.write("calibration: %.3f s/step, %.1f steps/epoch, %.0f s/epoch, %.0f s left, budget %.0f s -> %d epochs\n"
                 % (s, steps, epoch_s, left, budget, ep))
print(ep)
PY
)"
    echo "calibration chose EPOCHS=$EP" | tee -a "$RUN/stages.txt"
    [ "${EP:-0}" -ge 4 ] || { echo "fewer than 4 epochs fit ($EP): not starting the recovery run" | tee -a "$RUN/stages.txt"; exit 7; }
    echo "$EP" > "$REC/EPOCHS"
  fi
fi
EPOCHS="$(cat "$REC/EPOCHS")"
EVAL_EPOCHS="${HP_EVAL_EPOCHS:-}"   # e.g. "[4,16,32,48]": each full-package evaluation costs ~0.73 GPU-h
[ -n "$EVAL_EPOCHS" ] || EVAL_EPOCHS="$("$HP_PY" -c 'import sys; e=int(sys.argv[1]); print([x for x in (1,2,4,8,12,16,24,32,48,64,80,96,112,128,144) if x < e])' "$EPOCHS")"
cfg 01_b1_bf16.json "$REC/cfg.json" "$REC_EDIT"'c["epochs"]='"$EPOCHS"'; c["eval_epochs"]='"$EVAL_EPOCHS"
cp "$REC/cfg.json" "$RUN/cfg/recovery.json"
rm -f "$REC/STOP"
# watchdog: 40 min before the end of the allocation ask rx7q to save and exit at the next epoch boundary
( S=$(( $(left) - 2400 )); [ "$S" -gt 0 ] && sleep "$S"; touch "$REC/STOP" ) & WD=$!
for attempt in 1 2 3; do
  [ -s "$REC/result.json" ] && grep -q '"tag": "final"' "$REC/result.json" && break
  [ "$(left)" -gt 3000 ] || break
  stage "recovery-$attempt" "$(( $(left) - 900 ))s" bash "$HPG/trun.sh" "$NGPU" rx7q.py "$REC/cfg.json"
  grep -h "^EPOCH\|^EVAL\|^STOP\|^RESUMED\|rank check\|Error\|error" "$RUN/logs/recovery-$attempt.log" | tail -n 40
  [ -e "$REC/STOP" ] && break
done
kill "$WD" 2>/dev/null
if grep -q '"tag": "final"' "$REC/result.json" 2>/dev/null; then
  mkdir -p "$REC/ende"; cp -f "$REC/model.tch" "$REC/ende/model.tch"
  cp -f "$REC/state/opt.pt" "$REC/ende/opt.pt"; cp -f "$REC/state/state.json" "$REC/ende/state.json"
  echo "recovery run complete: $REC/ende" | tee -a "$RUN/stages.txt"
elif [ -s "$REC/state/model.tch" ] && [ "$(left)" -gt $(( EVAL_S + 600 )) ]; then
  # stopped early: evaluate the last saved state so the slot still ends with a measured point
  mkdir -p "$RUN/state-copy"; cp "$REC/state/model.tch" "$REC/state/state.json" "$RUN/state-copy/"
  cfg 00_start_arch.json "$RUN/cfg/eval-last.json" "$EV"'c["name"]="eval_last_state"; c["phase"]="bf16"; c["init"]="'"$RUN"'/state-copy/model.tch"; c["out"]="'"$RUN"'/eval-last"'
  stage eval-last "$(( $(left) - 300 ))s" bash "$HPG/trun.sh" "$NGPU" rx3a.py "$RUN/cfg/eval-last.json"
fi
"$HP_PY" "$HPG/curve.py" "$RUNP" > "$OUT/curve.tsv" 2> "$RUN/logs/curve.log"; cat "$OUT/curve.tsv"
"$HP_PY" "$HPG/timing_report.py" "$RUN" "$OUT/summary-$JOB.json" > "$RUN/logs/report.log" 2>&1
wait "$SHA_PID" 2>/dev/null; cat "$OUT/package_sha.txt"
cat "$RUN/stages.txt"
grep -q '"tag": "final"' "$REC/result.json" 2>/dev/null
