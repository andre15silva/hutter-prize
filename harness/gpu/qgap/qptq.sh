#!/bin/bash
# Slot 04: post-training quantiser screen (qptq.py) on one package, 1 GPU. Env: TAG, PKGROOT, PARENT, POINTS (json file
# under harness/gpu/qgap/, list of [scheme, params]), EVAL_STRIDE, N_MICRO. Output $HP_WORK/runs/04-qgap/$TAG/ptq.jsonl
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${TAG:?}" "${PKGROOT:?}" "${PARENT:?}" "${POINTS:?}"
A="$HP_WORK/runs/04-qgap/$TAG"; RUN="$A/jobs/$JOB"
source "$HPG/qgap/lib.sh"
mkdir -p "$RUN/logs"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
[ -s "$PARENT" ] || { echo "parent $PARENT missing" | tee -a "$RUN/stages.txt"; exit 6; }
LOCAL="/scratch/local/hp-04-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-04-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy || exit 5
hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/cfg.json" 'import json; c["overrides"]["window_size"]=2048; c["init"]="'"$PARENT"'"; c["out"]="'"$A"'/ptq"; c["fisher_cache"]="'"$A"'/fisher.pt"; c["eval_stride"]='"${EVAL_STRIDE:-2}"'; c["n_micro"]='"${N_MICRO:-64}"'; c["points"]=json.load(open("'"$HPG/qgap/$POINTS"'"))'
hp_stage ptq 300m bash "$HPG/trun.sh" 1 "$HPG/qgap/qptq.py" "$RUN/cfg.json" < /dev/null
grep -h "^POINT\|FISHER\|Error\|error" "$RUN/logs/ptq.log" | tail -n 60
cat "$RUN/stages.txt"
