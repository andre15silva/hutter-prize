#!/bin/bash
# Slot 01, D1: trainer bring-up on ONE A100 with the probe package. Bound to $HP_WORK/gpu-queue/bringup.sh
# (late-bound GPU slot, harness/slurm/gpu_slot.sbatch; 6 h limit, the stage timeouts add up to 4 h 50 min).
#
# Stages (each: own log $RUN/logs/<stage>.log, exit code in <stage>.rc, GPU memory samples in <stage>.gpu.csv;
# a failed stage does not stop the later ones):
#   selftest      GPU kernels the trainer needs (torch.compile/triton, flash-attn, fla attnres + KDA,
#                 flex_attention) on the host; if that fails, the script runs itself inside the build container
#                 (apptainer --nv), which repeats the selftest there; if both fail, the stages run on the host
#   stage         package -> node-local disk as one flat directory (copy time measured)
#   convert       only if the precomputed state is missing: shipped NP2 container -> strict.tch / warm_bf16.tch
#   pkgstats, dataset-check   documents, rows, micro-batches of the package; upstream's interface check (CPU)
#   eval-strict   upstream rx3a.py, phase fp32, 0 epochs: the strict deployed-form evaluation (int4 weight rows,
#                 int8 activations, fp32, window 2048) of the shipped container -> bits/token, scored positions
#   eval-bf16     the same weights de-quantized in the bf16-phase model (start point of a bf16 recovery run)
#   time-bf16     upstream rx7q.py with chain/01_b1_bf16.json (compiled), stopped after $N_BF16 optimizer steps
#   time-qat      upstream rx7r.py with chain/06_qat.json (fake-quant, size term, activation checkpointing),
#                 stopped after $N_QAT optimizer steps
#   time-fp32     upstream rx3a.py with chain/07_fp32.json, $E_FP32 epochs of the probe package
#   report        harness/gpu/timing_report.py -> $OUT/summary-<job>.json and $OUT/SUMMARY.json
# One optimizer step = 1,048,576 positions = 8 micro-batches of 131,072 (upstream's micro-batch) on one GPU, so
# the defaults time 1,280 (bf16) and 512 (qat) micro-batches; fp32 two epochs of the probe (about 450 on C40).
#
# Deviations from upstream's configurations (timing runs only; every one is recorded in $RUN/cfg/*.json under
# "_hp_edit"): start state = the shipped weights instead of b3, no carried optimizer moments, stop_step,
# periodic state saving off, scale_steps 8 instead of 256 (qat), plan length 400 epochs of the small probe package.
set -x
set -uo pipefail
HPG="${HPG:-/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/01-l0/harness/gpu}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
OUT="$HP_WORK/runs/l0-bringup"; RUN="$OUT/$JOB"
PKGROOT="${HP_PKG_ROOT:-$HP_WORK/pkg/neif2-c40}"
STATE="${HP_STATE:-$HP_TRAIN/state/neif2-shipped}"
N_BF16="${N_BF16:-160}"; N_QAT="${N_QAT:-64}"; E_FP32="${E_FP32:-2}"
SFX="${HP_IN_CONTAINER:+-container}"
mkdir -p "$RUN/logs" "$RUN/cfg"
date -u +%FT%TZ; hostname; nvidia-smi
LOCAL="/scratch/local/hp-l0-$JOB"
mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-l0-$JOB"; mkdir -p "$LOCAL"; }
export HP_CACHE_DIR="$LOCAL/cache$SFX"
hp_train_env "$LOCAL/pkg"
# a C compiler for triton's launcher stubs: the system gcc rather than a wrapper from a module path
if [ -z "${HP_IN_CONTAINER:-}" ] && [ -x /usr/bin/gcc ]; then export CC=/usr/bin/gcc; fi

stage() {   # stage <name> <timeout> <command ...>
  local name=$1 tmo=$2 rc t0 smi; shift 2
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 \
    > "$RUN/logs/$name.gpu.csv" 2>/dev/null & smi=$!
  t0=$(date +%s)
  timeout --signal=TERM --kill-after=90 "$tmo" "$@" > "$RUN/logs/$name.log" 2>&1; rc=$?
  kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null
  echo "$rc" > "$RUN/logs/$name.rc"
  echo "STAGE $name exit=$rc wall_s=$(( $(date +%s) - t0 )) $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
  tail -n 12 "$RUN/logs/$name.log"
  return $rc
}
cfg() { "$HP_PY" "$HPG/mkcfg.py" "$HP_T3/chain/$1" "$RUN/cfg/$2" "$3"; }

# ---- selftest; the container is the fallback
if [ -z "${HP_IN_CONTAINER:-}" ]; then
  trap 'rm -rf "$LOCAL"' EXIT
  cat "$HPG/../VERSION" "$HP_TRAIN/TREE_SHA256" "$HP_TRAIN/UPSTREAM_COMMIT" 2>/dev/null
  if ! stage selftest 20m "$HP_PY" "$HPG/gpu_selftest.py"; then
    echo "host selftest failed: trying the build container" | tee -a "$RUN/stages.txt"
    apptainer exec --nv --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B /scratch/local \
      --env "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}" --env "SLURM_JOB_ID=$JOB" --env HP_IN_CONTAINER=1 \
      --env "HPG=$HPG" --env "HP_PKG_ROOT=$PKGROOT" --env "HP_STATE=$STATE" \
      --env "N_BF16=$N_BF16" --env "N_QAT=$N_QAT" --env "E_FP32=$E_FP32" "$HP_SIF" bash "$HPG/bringup.sh"
    RC=$?
    [ $RC -ne 99 ] && exit $RC
    echo "selftest failed on the host AND in the container: the stages run on the host, expect failures" | tee -a "$RUN/stages.txt"
  fi
else
  stage selftest-container 20m "$HP_PY" "$HPG/gpu_selftest.py" || exit 99
  echo "running inside the build container" | tee -a "$RUN/stages.txt"
fi

# ---- data: flat package directory on node-local disk (symbolic links to /proj if the copy fails)
df -h "$LOCAL" /dev/shm | cat; free -g | sed -n 2p
stage stage 20m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link
ls -laL "$LOCAL/pkg"

# ---- weights: precomputed on CPU (harness/gpu/convert_weights.sh); converted here only if missing
if [ ! -s "$STATE/strict.tch" ] || [ ! -s "$STATE/warm_bf16.tch" ] || [ ! -s "$STATE/qrow.npz" ]; then
  STATE="$RUN/state"
  stage convert 40m bash "$HPG/convert_weights.sh" "$HP_BASE_CONTAINER" "$STATE" --warm
fi
head -c 1500 "$STATE/conv.json"; echo
"$HP_PY" "$HP_T3/mlp_lift.py" "$STATE/warm_bf16.tch" "$RUN/qat_start.tch" 2>&1 | tee "$RUN/logs/mlp_lift.log"

stage pkgstats 10m "$HP_PY" "$HPG/pkg_stats.py" "$LOCAL/pkg"
stage dataset-check 10m bash -c "cd '$TFT_TREE' && '$HP_PY' -m tft.dataset check '$LOCAL/pkg'"

# ---- (c) evaluations: 0 epochs, the full evaluation of rx3a.py over every document of the package
EV='c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["init_strict"]=True; '
cfg 00_start_arch.json eval-strict.json "$EV"'c["name"]="eval_strict"; c["phase"]="fp32"; c["init"]="'"$STATE"'/strict.tch"; c["out"]="'"$RUN"'/eval-strict"'
stage eval-strict 45m bash "$HPG/trun.sh" 1 rx3a.py "$RUN/cfg/eval-strict.json"
cfg 00_start_arch.json eval-bf16.json "$EV"'c["name"]="eval_bf16"; c["phase"]="bf16"; c["init"]="'"$STATE"'/warm_bf16.tch"; c["out"]="'"$RUN"'/eval-bf16"'
stage eval-bf16 20m bash "$HPG/trun.sh" 1 rx3a.py "$RUN/cfg/eval-bf16.json"
grep -h '^EVAL' "$RUN/logs/eval-strict.log" "$RUN/logs/eval-bf16.log" | tee -a "$RUN/stages.txt"

# ---- (d) throughput of the three training phases at upstream's micro-batch
TM='c["epochs"]=400; c["state_every"]=0; c["keep_every"]=0; c["eval_every"]=0; c["eval_epochs"]=[]; '
cfg 01_b1_bf16.json time-bf16.json "$TM"'c["name"]="time_bf16"; c["init"]="'"$STATE"'/warm_bf16.tch"; c["out"]="'"$RUN"'/time-bf16"; c["stop_step"]='"$N_BF16"
stage time-bf16 50m bash "$HPG/trun.sh" 1 rx7q.py "$RUN/cfg/time-bf16.json"

cfg 06_qat.json time-qat.json "$TM"'c["name"]="time_qat"; c["init"]="'"$RUN"'/qat_start.tch"; c["mixed"]="'"$STATE"'/qrow.npz"; c["out"]="'"$RUN"'/time-qat"; c["stop_step"]='"$N_QAT"'; c["scale_steps"]=8; c["keep_epochs"]=[]; [c.pop(k, None) for k in ("init_opt", "init_opt_arch", "init_opt_phase")]'
stage time-qat 60m bash "$HPG/trun.sh" 1 rx7r.py "$RUN/cfg/time-qat.json"

cfg 07_fp32.json time-fp32.json 'c["name"]="time_fp32"; c["init"]="'"$STATE"'/strict.tch"; c["mixed"]="'"$STATE"'/qrow.npz"; c["out"]="'"$RUN"'/time-fp32"; c["epochs"]='"$E_FP32"'; c["eval"]=False'
stage time-fp32 75m bash "$HPG/trun.sh" 1 rx3a.py "$RUN/cfg/time-fp32.json"

# ---- report
rm -f "$RUN/qat_start.tch" "$RUN"/time-*/model.tch "$RUN"/time-*/init_q0_model.tch
"$HP_PY" "$HPG/timing_report.py" "$RUN" "$OUT/summary-$JOB.json" > "$RUN/logs/report.log" 2>&1
cp "$OUT/summary-$JOB.json" "$OUT/SUMMARY.json" 2>/dev/null
cat "$RUN/stages.txt"; cat "$OUT/summary-$JOB.json"
grep -q '"bits_per_tok"' "$RUN/eval-strict/result.json" 2>/dev/null   # exit status: did the strict evaluation produce a number
