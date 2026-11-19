#!/bin/bash
# Slot 08: ONE arm of the weight-tying pilot (bf16 fine-tune with upstream's rx7q.py), resumable.
# Bound with  bash exp08/gpu/tie08/bind08.sh <slot> <env file>; started again (same or later job) it continues.
# Variables (env file):
#   ARM       arm name (directory $HP_WORK/runs/08-tie/$TAG/$ARM)
#   TAG       package tag (full | c40);  PKGROOT package root
#   LAYOUT    T2 | T2M | T4: the tied init (tie08.py init) is built for this layout
#   TIE       1 = the partner matrices are ONE parameter during training (rx7q_tie.py); 0 = same init, untied
#             (the damage control: what the averaged start costs without the capacity loss)
#   EPOCHS, EVAL_EPOCHS   plan length and evaluation epochs (template chain/01_b1_bf16.json: upstream's b1 schedule)
#   STOP_MARGIN seconds before the allocation ends at which rx7q stops at the next epoch end (default 2400)
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${ARM:?}" "${TAG:?}" "${LAYOUT:?}" "${TIE:?}" "${EPOCHS:?}" "${EVAL_EPOCHS:?}"
PKGROOT="${PKGROOT:-$HP_WORK/pkg/neif2-full}"
STATE="$HP_TRAIN/state/neif2-shipped"
WARM="$STATE/warm_bf16.tch"
TEMPLATE="$HP_T3/chain/01_b1_bf16.json"
A="$HP_WORK/runs/08-tie/$TAG/$ARM"; RUN="$A/jobs/$JOB"
source "$HPG/growth/lib.sh"
mkdir -p "$RUN/logs" "$A/init"
T_END="$(hp_t_end)"; STOP_MARGIN="${STOP_MARGIN:-2400}"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
echo "arm $ARM layout $LAYOUT tie $TIE pkg $PKGROOT epochs $EPOCHS; allocation ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
LOCAL="/scratch/local/hp-08-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-08-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file" | tee -a "$RUN/stages.txt"; exit 5; }
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5

# ---------------- init (once; deterministic, identical for the TIE=1 and TIE=0 arms of a layout)
INIT="$A/init/init.tch"
if [ ! -s "$INIT" ]; then
  "$HP_PY" "$HPG/tie08/tie08.py" init "$WARM" "$INIT.tmp" --layout "$LAYOUT" > "$A/init/init.log" 2>&1 \
    && mv "$INIT.tmp" "$INIT" && mv "$INIT.tmp.json" "$INIT.json"
  [ -s "$INIT" ] || { echo "init failed" | tee -a "$RUN/stages.txt"; exit 6; }
fi

# ---------------- run configuration (once; the resume signature)
if [ ! -s "$A/cfg.json" ]; then
  E='c["name"]="t08_'"$ARM"'"; c["out"]="'"$A"'/train"; c["keep_every"]=10; c["state_every"]=1; c.pop("stop_step", None); '
  E="$E"'c["init"]="'"$INIT"'"; c["epochs"]='"$EPOCHS"'; c["eval_epochs"]='"$EVAL_EPOCHS"'; c["tie08"]={"layout": "'"$LAYOUT"'", "tie": '"$TIE"'}; '
  hp_cfg "$TEMPLATE" "$A/cfg.tmp" "$E" && mv "$A/cfg.tmp" "$A/cfg.json"
fi
cp "$A/cfg.json" "$RUN/cfg.json"

# ---------------- eval0 (once): the averaged start state (untied model, copies identical)
if [ ! -s "$A/eval0/result.json" ]; then
  hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/eval0.json" 'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["init_strict"]=True; c["name"]="t08_'"$ARM"'_eval0"; c["phase"]="bf16"; c["init"]="'"$INIT"'"; c["out"]="'"$RUN"'/eval0"'
  hp_stage eval0 90m bash "$HPG/trun.sh" "$NGPU" rx3a.py "$RUN/eval0.json" && mkdir -p "$A/eval0" && cp "$RUN/eval0/result.json" "$A/eval0/"
fi

# ---------------- train
TRAINER=rx7q.py
if [ "$TIE" = 1 ]; then TRAINER="$HPG/tie08/rx7q_tie.py"; export TIE08_LAYOUT="$LAYOUT"; else unset TIE08_LAYOUT; fi
rm -f "$A/train/STOP"
( S=$(( $(hp_left) - STOP_MARGIN )); [ "$S" -gt 0 ] && sleep "$S"; mkdir -p "$A/train"; touch "$A/train/STOP" ) & WD=$!
for attempt in 1 2 3; do
  grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null && break
  [ "$(hp_left)" -gt $(( STOP_MARGIN / 2 + 600 )) ] || break
  hp_stage "train-$attempt" "$(( $(hp_left) - 600 ))s" bash "$HPG/trun.sh" "$NGPU" "$TRAINER" "$A/cfg.json"
  grep -h "^EPOCH\|^EVAL\|^STOP\|^RESUMED\|tie08\|rank check\|Error\|error" "$RUN/logs/train-$attempt.log" | tail -n 30
  [ -e "$A/train/STOP" ] && break
done
kill "$WD" 2>/dev/null
"$HP_PY" "$HPG/growth/arm_curve.py" "$A" > "$A/curve.tsv" 2> "$RUN/logs/curve.log"; cat "$A/curve.tsv"
if grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null; then
  echo "arm $ARM complete ($EPOCHS epochs)" | tee -a "$RUN/stages.txt"; touch "$A/DONE"; rm -rf "$A/train/state.old"
else
  echo "arm $ARM not complete: start the slot again to continue" | tee -a "$RUN/stages.txt"
fi
cat "$RUN/stages.txt"
