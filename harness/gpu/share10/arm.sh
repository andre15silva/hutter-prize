#!/bin/bash
# Slot 10: ONE arm of the MLP weight-sharing experiment (bf16 fine-tune with upstream's rx7q.py), resumable.
# Derived from slot 05's harness/gpu/growth/arm.sh (exp/05-growth); only the init and one config override differ.
# Bind:   bash harness/gpu/share10/bind10.sh <slot> share10/arm.sh <env file>
# Submit: sbatch -A $HP_ACCOUNT --gpus=<n> -t <hh:mm:ss> -J hp-gpu-10-<x> --export=ALL,SLOT=<slot> harness/slurm/gpu_slot.sbatch
#
# Variables (env file):
#   ARM, TAG, PKGROOT   as slot 05 (TAG c40 | full)
#   PATTERN     mlp_weight_sharing_pattern, comma list of 16 ints (e.g. 0,0,1,1,...,7,7 = adjacent pairs)
#   SHARE_MODE  first (MLP of the group's first layer, default) | align (unit-aligned average: destroys the model)
#   PARENT      start state (default: the de-quantized shipped weights warm_bf16.tch = the control's init)
#   TEMPLATE    run configuration to copy. Matched arms: the control's own cfg.json (then only name/out/init and the
#               sharing pattern differ: schedule, epochs, eval epochs, seed are the control's).
#   EPOCHS, EVAL_EPOCHS  only if TEMPLATE has none
#   NGPU, STOP_MARGIN    as slot 05
# Stages: stage, init (once), cfg (once), eval0 (once), train (resumable), curve.
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${ARM:?}" "${TAG:?}" "${PATTERN:?}"
PKGROOT="${PKGROOT:-$HP_WORK/pkg/neif2-c40}"
STATE="$HP_TRAIN/state/neif2-shipped"
PARENT="${PARENT:-$STATE/warm_bf16.tch}"
TEMPLATE="${TEMPLATE:-$HP_T3/chain/01_b1_bf16.json}"
A="$HP_WORK/runs/10-share/$TAG/$ARM"; RUN="$A/jobs/$JOB"
source "$HPG/share10/lib.sh"
mkdir -p "$RUN/logs" "$A/init"
T_END="$(hp_t_end)"; STOP_MARGIN="${STOP_MARGIN:-2400}"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
echo "arm $ARM pattern $PATTERN mode ${SHARE_MODE:-first} pkg $PKGROOT template $TEMPLATE; allocation ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
LOCAL="/scratch/local/hp-10-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-10-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file" | tee -a "$RUN/stages.txt"; exit 5; }
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
PATJSON="[$PATTERN]"

# ---------------- init (once): shared MLPs from the parent
INIT="$A/init/init.tch"
if [ ! -s "$INIT" ]; then
  "$HP_PY" -I "$HPG/share10/mlp_share_init.py" "$PARENT" "$INIT.tmp" --pattern "$PATTERN" \
    --mode "${SHARE_MODE:-first}" --meta "$A/init/share.json" 2>&1 | tee "$RUN/logs/init.log" && mv "$INIT.tmp" "$INIT"
  [ -s "$INIT" ] || { echo "init failed" | tee -a "$RUN/stages.txt"; exit 6; }
fi

# ---------------- run configuration (once; later jobs must use the identical file: it is the resume signature)
if [ ! -s "$A/cfg.json" ]; then
  E='c["name"]="s10_'"$ARM"'"; c["out"]="'"$A"'/train"; c["overrides"]["mlp_weight_sharing_pattern"]='"$PATJSON"'; c["keep_every"]=10; c["state_every"]=1; c.pop("stop_step", None); '
  E="$E"'c["init"]="'"$INIT"'"; '
  [ -n "${EPOCHS:-}" ] && E="$E"'c["epochs"]='"$EPOCHS"'; '
  [ -n "${EVAL_EPOCHS:-}" ] && E="$E"'c["eval_epochs"]='"$EVAL_EPOCHS"'; '
  hp_cfg "$TEMPLATE" "$A/cfg.tmp" "$E" && mv "$A/cfg.tmp" "$A/cfg.json"
  cp "$TEMPLATE" "$A/template.json"
fi
cp "$A/cfg.json" "$RUN/cfg.json"
EPOCHS_PLAN="$("$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["epochs"])' "$A/cfg.json")"

# ---------------- eval0 (once): the arm's start state on this package
if [ ! -s "$A/eval0/result.json" ]; then
  hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/eval0.json" 'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["init_strict"]=True; c["name"]="s10_'"$ARM"'_eval0"; c["phase"]="bf16"; c["init"]="'"$INIT"'"; c["out"]="'"$RUN"'/eval0"; c["overrides"]["mlp_weight_sharing_pattern"]='"$PATJSON"
  hp_stage eval0 90m bash "$HPG/trun.sh" "$NGPU" rx3a.py "$RUN/eval0.json" && mkdir -p "$A/eval0" && cp "$RUN/eval0/result.json" "$A/eval0/"
fi

# ---------------- train (rx7q resumes from $A/train/state when it exists)
rm -f "$A/train/STOP"
( S=$(( $(hp_left) - STOP_MARGIN )); [ "$S" -gt 0 ] && sleep "$S"; mkdir -p "$A/train"; touch "$A/train/STOP" ) & WD=$!
for attempt in 1 2 3; do
  grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null && break
  [ "$(hp_left)" -gt $(( STOP_MARGIN / 2 + 600 )) ] || break
  hp_stage "train-$attempt" "$(( $(hp_left) - 600 ))s" bash "$HPG/trun.sh" "$NGPU" rx7q.py "$A/cfg.json"
  grep -h "^EPOCH\|^EVAL\|^STOP\|^RESUMED\|rank check\|Error\|error" "$RUN/logs/train-$attempt.log" | tail -n 30
  [ -e "$A/train/STOP" ] && break
done
kill "$WD" 2>/dev/null
"$HP_PY" "$HPG/share10/arm_curve.py" "$A" > "$A/curve.tsv" 2> "$RUN/logs/curve.log"; cat "$A/curve.tsv"
if grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null; then
  echo "arm $ARM complete ($EPOCHS_PLAN epochs)" | tee -a "$RUN/stages.txt"; touch "$A/DONE"; rm -rf "$A/train/state.old"
else
  echo "arm $ARM not complete: start the slot again to continue" | tee -a "$RUN/stages.txt"
fi
cat "$RUN/stages.txt"
