#!/bin/bash
# Slot 08: hashed n-gram memory pilot arm, matched to the train-a recovery run (the control): the recovery's own
# cfg.json is the template (60-epoch b1 plan, seed, loader permutations, eval epochs 4/16/32/48), changed only in
# name, out, init (parent + zero-projection tables: function-preserving) and stop_at (STOP_AT epochs, after that
# epoch's evaluation). Control values: recovery result.json evals (e4 1.4063027, e16 1.3863909).
# Variables (env file): ARM, HNM_K, HNM_D, STOP_AT, PKGROOT, STOP_MARGIN.
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${ARM:?}" "${HNM_K:?}" "${HNM_D:?}" "${STOP_AT:?}"
PKGROOT="${PKGROOT:-$HP_WORK/pkg/neif2-full}"
WARM="$HP_TRAIN/state/neif2-shipped/warm_bf16.tch"
TEMPLATE="$HP_WORK/runs/l0-train-a/recovery/cfg.json"
A="$HP_WORK/runs/08-hnm/full/$ARM"; RUN="$A/jobs/$JOB"
source "$HPG/growth/lib.sh"
mkdir -p "$RUN/logs" "$A/init"
T_END="$(hp_t_end)"; STOP_MARGIN="${STOP_MARGIN:-1800}"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
echo "arm $ARM K $HNM_K D $HNM_D stop_at $STOP_AT; allocation ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
LOCAL="/scratch/local/hp-08h-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-08h-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file" | tee -a "$RUN/stages.txt"; exit 5; }
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
INIT="$A/init/init.tch"
if [ ! -s "$INIT" ]; then
  ( cd "$HP_T3/tree" && "$HP_PY" "$HPG/hnm08/hnm08.py" init "$WARM" "$INIT.tmp" --k "$HNM_K" --d "$HNM_D" ) > "$A/init/init.log" 2>&1 \
    && mv "$INIT.tmp" "$INIT" && mv "$INIT.tmp.json" "$INIT.json"
  [ -s "$INIT" ] || { echo "init failed" | tee -a "$RUN/stages.txt"; cat "$A/init/init.log"; exit 6; }
fi
if [ ! -s "$A/cfg.json" ]; then
  E='c["name"]="h08_'"$ARM"'"; c["out"]="'"$A"'/train"; c["init"]="'"$INIT"'"; c["stop_at"]='"$STOP_AT"'; c["hnm08"]={"k": '"$HNM_K"', "d": '"$HNM_D"'}; '
  hp_cfg "$TEMPLATE" "$A/cfg.tmp" "$E" && mv "$A/cfg.tmp" "$A/cfg.json"
fi
cp "$A/cfg.json" "$RUN/cfg.json"
export HNM08_K="$HNM_K" HNM08_D="$HNM_D"
rm -f "$A/train/STOP"
( S=$(( $(hp_left) - STOP_MARGIN )); [ "$S" -gt 0 ] && sleep "$S"; mkdir -p "$A/train"; touch "$A/train/STOP" ) & WD=$!
for attempt in 1 2 3; do
  grep -q "STOP at epoch $STOP_AT" "$RUN"/logs/train-*.log 2>/dev/null && break
  [ "$(hp_left)" -gt $(( STOP_MARGIN / 2 + 600 )) ] || break
  hp_stage "train-$attempt" "$(( $(hp_left) - 600 ))s" bash "$HPG/trun.sh" "$NGPU" "$HPG/hnm08/rx7q_hnm.py" "$A/cfg.json"
  grep -h "^EPOCH\|^EVAL\|^STOP\|^RESUMED\|hnm08\|Error\|error" "$RUN/logs/train-$attempt.log" | grep -v UserWarning | tail -n 30
  [ -e "$A/train/STOP" ] && break
done
kill "$WD" 2>/dev/null
cat "$RUN/stages.txt"
