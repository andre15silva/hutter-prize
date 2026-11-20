#!/bin/bash
# Slot 12 (ship-once, tier 3): can a COMPRESSOR-SIDE fine-tune on the budget of one CPU core recover the damage of a
# smaller shipped weight set?  Idea: comp9 carries a cheaper W0 (here: slot 03's snap7 candidates c05/c07, -103 KB /
# -617 KB per copy), fine-tunes it on enwik9 during its spare time, and writes the result W' (int4, +-7 grid) into
# archive9; only archive9 pays for W'.  Break-even: dCE(W' vs shipped) < |dC0| / 56.65 MB per bit/token.
# Budget (measured, slot 12): comp9 has 5.3 h spare + ~6 h from fully batching its transformer (slot 08) = ~11 h;
# one core trains ~0.7-2.7 M rows/h (job 18375314, matmul-bound PyTorch on EPYC 9534) => <= ~30 M rows = 5 % of an epoch.
#
# Arms (1 GPU, sequential; QAT phase as upstream's chain/06_qat.json, lambda 2.7e-9, grid +-7, start scales grafted from
# the start state as slot 04's shipcont arm, constant LR multiplier MULT, optimizer batch 262,144 positions):
#   ship-m05 : start = shipped strict.tch, MULT 0.05     (control: what the fine-tune itself costs/gains)
#   c07-m05  : start = c07-snap7-full,     MULT 0.05
#   c07-m20  : start = c07-snap7-full,     MULT 0.20
#   c05-m05  : start = c05-snap7-m0100k,   MULT 0.05
# Checkpoints at 38 and 114 optimizer steps (~10 M and ~30 M positions).  Each checkpoint: strict deployed-form
# evaluation on the C40 package (slot 04's qeval.py; c00 there = 1.279962), and the shipped/c05/c07 start points are
# known from the slot-03 GPU screen (1.279962 / 1.300437 / 1.375622).
# Expected cost: staging by links (no 203 GB copy; the fine-tune reads 1.5 % of the package), 4 x ~5 min training,
# 8 + 4 C40 evaluations x ~4 min, inits ~4 x 5 min => ~2-3 GPU-h on one A100.  Containers of the checkpoints: CPU,
# afterwards, with slot 04's export/export_arm.sbatch (not part of this job).
#
# Run inside a 1-GPU allocation:   bash harness/explore/12/gpu/bind12.sh s12-ftrec   then the lead submits
#   sbatch -A $HP_ACCOUNT --gpus=1 -t 05:00:00 -J hp-gpu-12 --export=ALL,SLOT=s12-ftrec harness/slurm/gpu_slot.sbatch
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"          # snapshot of harness/gpu (main) + explore/12 next to it
X12="${X12:?}"                                   # snapshot of harness/explore/12/gpu
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
R="$HP_WORK/runs/e12/ftrec"; RUN="$R/jobs/$JOB"; mkdir -p "$RUN/logs"
source "$X12/from04/lib.sh"
T_END="$(hp_t_end)"
date -u +%FT%TZ; hostname; nvidia-smi
NGPU=1
STATE="$HP_TRAIN/state/neif2-shipped"
SCR="$HP_RUNS/l0-screen03/18345876"
PARENT_OPT="$HP_WORK/runs/l0-train-a/recovery/ende/opt.pt"
FULL="$HP_WORK/pkg/neif2-full"; C40="$HP_WORK/pkg/neif2-c40"
LOCAL="/scratch/local/hp-12-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-12-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"

# private copy of upstream's 3_train with the patched trainer (save_steps, save at stop_step)
T3C="$LOCAL/3_train"; cp -r "$HP_T3" "$T3C"
"$HP_PY" "$X12/patch_rx7r.py" "$HP_T3/tree/rx7r.py" "$T3C/tree/rx7r_s12.py" || exit 6
export HP_T3="$T3C"
hp_stage stage-full 20m bash "$HPG/stage_pkg.sh" "$FULL" "$LOCAL/full" link || exit 5
hp_stage stage-c40 20m bash "$HPG/stage_pkg.sh" "$C40" "$LOCAL/c40" link || exit 5
U="$HP_PY $X12/from04/qarm_util.py"
$U mixed "$STATE/qrow.npz" 7 "$R/mixed_q7.npz" || exit 6

STEPS="${STEPS:-114}"; SAVE="${SAVE:-[38,114]}"
ARMS="${ARMS:-ship-m05:$STATE/strict.tch:0.05 c07-m05:$SCR/c07-snap7-full/state/strict.tch:0.05 c07-m20:$SCR/c07-snap7-full/state/strict.tch:0.20 c05-m05:$SCR/c05-snap7-m0100k/state/strict.tch:0.05}"

evalc40() {   # evalc40 <model.tch> <out dir>: strict fp32 deployed-form CE on C40
  local m=$1 o=$2
  [ -s "$o/result.json" ] && return 0
  rm -rf "$o.tmp"; mkdir -p "$o.tmp"
  hp_train_env "$LOCAL/c40"
  hp_cfg "$HP_T3/chain/00_start_arch.json" "$o.tmp/cfg.json" 'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["name"]="s12_eval"; c["out"]="'"$o.tmp"'"; c["phase"]="fp32"; c["init"]="'"$m"'"; c["init_kind"]="quant"; c["mixed"]="'"$R/mixed_q7.npz"'"'
  hp_stage "eval-$(basename "$(dirname "$o")")-$(basename "$o")" 40m bash "$HPG/trun.sh" "$NGPU" "$X12/from04/qeval.py" "$o.tmp/cfg.json" \
    && [ -s "$o.tmp/result.json" ] && rm -rf "$o" && mv "$o.tmp" "$o"
}

for spec in $ARMS; do
  IFS=: read -r ARM START MULT <<< "$spec"
  A="$R/arms/$ARM"; mkdir -p "$A/init"
  [ -e "$A/DONE" ] && continue
  echo "arm $ARM start $START mult $MULT steps $STEPS save $SAVE" | tee -a "$RUN/stages.txt"
  hp_train_env "$LOCAL/full"; export TFT_OPTIMIZER_BATCH_TOKENS=262144
  if [ ! -s "$A/init/state0/state.json" ]; then
    "$HP_PY" -I "$HP_T3/mlp_lift.py" "$START" "$A/init/start.tch" > "$A/init/lift.log" || exit 6
    E='c["name"]="s12_'"$ARM"'"; c["out"]="'"$A"'/train"; c["init"]="'"$A"'/init/start.tch"; c["mixed"]="'"$R"'/mixed_q7.npz"; '
    E="$E"'c["init_opt"]="'"$PARENT_OPT"'"; c["epochs"]=1; c["eval_epochs"]=[]; c["keep_every"]=0; c["keep_epochs"]=[]; c["state_every"]=0; '
    E="$E"'c["scale_steps"]=64; c["rate_term"]["lambda"]=2.7e-9; c["lr"]=0.0005; c["cosine_exact"]={"from": '"$MULT"', "to": '"$MULT"'}; '
    E="$E"'c["stop_step"]='"$STEPS"'; c["save_steps"]='"$SAVE"'; c.pop("init_only", None); '
    hp_cfg "$HP_T3/chain/06_qat.json" "$A/cfg.json" "$E" || exit 6
    rm -rf "$A/train"
    hp_cfg "$A/cfg.json" "$RUN/init-$ARM.json" 'c["init_only"]=True'
    hp_stage "init-$ARM" 60m bash "$HPG/trun.sh" "$NGPU" rx7r_s12.py "$RUN/init-$ARM.json" || exit 6
    $U graft-scales "$A/train/state" "$START" "$A/init/graft_from.json" > "$RUN/logs/graft-$ARM.log" 2>&1
    [ -s "$A/init/graft_from.json" ] || { echo "graft failed for $ARM" | tee -a "$RUN/stages.txt"; exit 6; }
    rm -rf "$A/init/state0"; cp -r "$A/train/state" "$A/init/state0"
  fi
  if [ ! -s "$A/train/model.tch" ]; then
    hp_stage "train-$ARM" 60m bash "$HPG/trun.sh" "$NGPU" rx7r_s12.py "$A/cfg.json"
    grep -h "STOP_STEP\|S12 saved\|cosine_exact\|RESUMED\|Error" "$RUN/logs/train-$ARM.log" | tail -n 8
  fi
  evalc40 "$A/init/state0/model.tch" "$A/eval-s0"
  for s in $(echo "$SAVE" | tr -d '[] ' | tr ',' ' '); do
    [ -s "$A/train/model_s$s.tch" ] && evalc40 "$A/train/model_s$s.tch" "$A/eval-s$s"
  done
  [ -s "$A/eval-s$STEPS/result.json" ] && touch "$A/DONE"
done
"$HP_PY" "$X12/ftrec_report.py" "$R" | tee "$R/report.txt"
cat "$RUN/stages.txt"
