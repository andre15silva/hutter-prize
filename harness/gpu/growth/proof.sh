#!/bin/bash
# Slot 05, job A (1 GPU, C40 probe package, ~1 h): function preservation, saliency/density, throughput by MLP width.
# Bound with harness/gpu/growth/bind05.sh proof05 growth/proof.sh 05-growth/proof.
#
#   init        CPU: shipped warm_bf16 -> d_mlp 1280 / 1536 (zero down columns), shipped strict -> 1536; checks
#   eval-*      upstream rx3a.py, 0 epochs, every document of C40: bf16 phase for the parent and the widened states,
#               fp32 strict phase (int4 rows, int8 activations) for the parent and the widened strict state.
#               Function preservation = |bits(widened) - bits(parent)| in the same phase, same job, same node.
#   fisher      harness/gpu/growth/fisher_units.py on the parent (64 micro-batches of 65,536): per-unit saliency,
#               activation density (relu > 0, nonzero int8 code); -> prune to 768 and 896 by saliency
#   eval-p*     the pruned states without fine-tuning (the zero-training end of the reverse direction)
#   time-*      upstream rx7q.py, chain/01_b1_bf16.json, compiled, stop_step 64, for d_mlp 768/1024/1280/1536
#               (1536 also at micro-batch 65,536 if 131,072 does not fit into 40 GB)
#   report      $RUN/proof.json + harness/gpu/timing_report.py -> $RUN/timing.json
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
OUT="$HP_WORK/runs/05-growth/proof"; RUN="$OUT/$JOB"
source "$HPG/growth/lib.sh"
PKGROOT="${HP_PKG_ROOT:-$HP_WORK/pkg/neif2-c40}"
STATE="$HP_TRAIN/state/neif2-shipped"
NSTEP="${NSTEP:-64}"
mkdir -p "$RUN/cfg" "$RUN/init" "$RUN/logs"
date -u +%FT%TZ; hostname; nvidia-smi
cat "$HPG/../VERSION" 2>/dev/null
LOCAL="/scratch/local/hp-05-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-05-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
hp_stage stage 20m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link

# ---- init states (CPU, seconds)
R="$HP_PY $HPG/growth/mlp_resize.py"
I="$RUN/init"
for d in 1280 1536; do
  $R widen "$STATE/warm_bf16.tch" "$I/w${d}_bf16.tch" --d-new $d --seed 5
  $R check "$STATE/warm_bf16.tch" "$I/w${d}_bf16.tch" --meta "$I/w${d}_bf16.tch.json" --build > "$RUN/logs/check-w$d.json" 2>&1 \
    || echo "CHECK FAILED w$d" | tee -a "$RUN/stages.txt"
done
$R widen "$STATE/strict.tch" "$I/w1536_strict.tch" --d-new 1536 --seed 5
$R check "$STATE/strict.tch" "$I/w1536_strict.tch" --meta "$I/w1536_strict.tch.json" --build > "$RUN/logs/check-s1536.json" 2>&1 \
  || echo "CHECK FAILED s1536" | tee -a "$RUN/stages.txt"

EV='c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["init_strict"]=True; '
evalrun() {   # evalrun <name> <phase> <init> <d_mlp>
  hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/cfg/$1.json" "$EV"'c["name"]="'"$1"'"; c["phase"]="'"$2"'"; c["init"]="'"$3"'"; c["out"]="'"$RUN/$1"'"; c["overrides"]["d_mlp"]='"$4"
  hp_stage "$1" 40m bash "$HPG/trun.sh" 1 rx3a.py "$RUN/cfg/$1.json"
}
evalrun eval-bf16-1024 bf16 "$STATE/warm_bf16.tch" 1024
evalrun eval-bf16-1536 bf16 "$I/w1536_bf16.tch" 1536
evalrun eval-bf16-1280 bf16 "$I/w1280_bf16.tch" 1280
evalrun eval-strict-1024 fp32 "$STATE/strict.tch" 1024
evalrun eval-strict-1536 fp32 "$I/w1536_strict.tch" 1536

# ---- saliency + density on the parent, pruned states, their post-hoc evaluation
hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/cfg/fisher.json" 'c["init"]="'"$STATE"'/warm_bf16.tch"; c["out"]="'"$RUN"'/fisher.npz"; c["n_micro"]=64; c["act_scales"]="'"$STATE"'/strict.tch"'
TFT_MICRO_BATCH_TOKENS=65536 hp_stage fisher 30m bash "$HPG/trun.sh" 1 "$HPG/growth/fisher_units.py" "$RUN/cfg/fisher.json"
if [ -s "$RUN/fisher.npz" ]; then
  for d in 768 896; do
    $R prune "$STATE/warm_bf16.tch" "$I/p${d}_bf16.tch" --d-new $d --saliency "$RUN/fisher.npz"
    $R check "$STATE/warm_bf16.tch" "$I/p${d}_bf16.tch" --meta "$I/p${d}_bf16.tch.json" --build > "$RUN/logs/check-p$d.json" 2>&1 \
      || echo "CHECK FAILED p$d" | tee -a "$RUN/stages.txt"
  done
  evalrun eval-bf16-p768 bf16 "$I/p768_bf16.tch" 768
  evalrun eval-bf16-p896 bf16 "$I/p896_bf16.tch" 896
fi

# ---- throughput of the bf16 training phase by width (compiled rx7q, upstream's micro-batch)
TM='c["epochs"]=400; c["state_every"]=0; c["keep_every"]=0; c["eval_every"]=0; c["eval_epochs"]=[]; c["stop_step"]='"$NSTEP"'; '
timerun() {   # timerun <name> <init> <d_mlp>
  hp_cfg "$HP_T3/chain/01_b1_bf16.json" "$RUN/cfg/$1.json" "$TM"'c["name"]="'"$1"'"; c["init"]="'"$2"'"; c["out"]="'"$RUN/$1"'"; c["overrides"]["d_mlp"]='"$3"
  hp_stage "$1" 30m bash "$HPG/trun.sh" 1 rx7q.py "$RUN/cfg/$1.json"
}
timerun time-bf16-1024 "$STATE/warm_bf16.tch" 1024
timerun time-bf16-1536 "$I/w1536_bf16.tch" 1536 || {
  grep -qi "out of memory" "$RUN/logs/time-bf16-1536.log" && TFT_MICRO_BATCH_TOKENS=65536 timerun time-bf16-1536-m64k "$I/w1536_bf16.tch" 1536; }
timerun time-bf16-1280 "$I/w1280_bf16.tch" 1280
[ -s "$I/p768_bf16.tch" ] && timerun time-bf16-768 "$I/p768_bf16.tch" 768

# ---- report
"$HP_PY" "$HPG/timing_report.py" "$RUN" "$RUN/timing.json" > "$RUN/logs/timing_report.log" 2>&1
"$HP_PY" "$HPG/growth/proof_report.py" "$RUN" > "$RUN/proof.json" 2> "$RUN/logs/proof_report.log"
cat "$RUN/proof.json"; cat "$RUN/stages.txt"
rm -f "$RUN"/time-*/model.tch
