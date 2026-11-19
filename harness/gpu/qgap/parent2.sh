#!/bin/bash
# Slot 04: a second bf16 stage on top of the train-a recovery parent, as upstream's b2 (chain/02_b2_bf16.json:
# init = the previous stage's model AND optimizer moments, cosine LR multiplier 1.0 -> 0.025 over the stage, fastmuon,
# compiled), changed only in name/out/init/init_opt/epochs/eval/keep. Upstream: b1 1.34746 -> b2 1.34497 (100 epochs).
# Ours: recovery 1.3477 (60 epochs, b1-like) -> this stage. Resumable (same slot again continues). Output: $A/train/model.tch
# (+ state/opt.pt), the parent of the p2-* QAT arms.
# Env: TAG, NAME, PKGROOT, PARENT, PARENT_OPT, EPOCHS, NGPU, STOP_MARGIN
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${TAG:?}" "${NAME:?}" "${PKGROOT:?}" "${PARENT:?}" "${PARENT_OPT:?}" "${EPOCHS:?}"
A="$HP_WORK/runs/04-qgap/$TAG/$NAME"; RUN="$A/jobs/$JOB"
source "$HPG/qgap/lib.sh"
mkdir -p "$RUN/logs"
T_END="$(hp_t_end)"; STOP_MARGIN="${STOP_MARGIN:-2400}"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
LOCAL="/scratch/local/hp-04-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-04-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
[ -s "$PARENT" ] && [ -s "$PARENT_OPT" ] || { echo "parent missing" | tee -a "$RUN/stages.txt"; exit 6; }
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
if [ ! -s "$A/cfg.json" ]; then
  sha256sum "$PARENT" "$PARENT_OPT" > "$A/parent.sha256"
  E='c["name"]="q04_'"$NAME"'"; c["out"]="'"$A"'/train"; c["init"]="'"$PARENT"'"; c["init_opt"]="'"$PARENT_OPT"'"; '
  E="$E"'c["epochs"]='"$EPOCHS"'; c["eval_epochs"]=[]; c["keep_every"]=10; c["state_every"]=1; '
  hp_cfg "$HP_T3/chain/02_b2_bf16.json" "$A/cfg.tmp" "$E" && mv "$A/cfg.tmp" "$A/cfg.json" || exit 6
fi
cp "$A/cfg.json" "$RUN/cfg.json"
rm -f "$A/train/STOP"
( S=$(( $(hp_left) - STOP_MARGIN )); [ "$S" -gt 0 ] && sleep "$S"; mkdir -p "$A/train"; touch "$A/train/STOP" ) & WD=$!
for attempt in 1 2 3; do
  grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null && break
  [ "$(hp_left)" -gt $(( STOP_MARGIN / 2 + 600 )) ] || break
  SG=""
  if [ "$NGPU" -gt 1 ]; then
    ( n=0; csv="$RUN/logs/train-$attempt.gpu.csv"; sleep 600
      while sleep 10; do
        if tail -n "$NGPU" "$csv" 2>/dev/null | awk -F', *' '$3==0{i++} $3>=50{b++} END{exit !(i>0 && b>0)}'; then n=$((n+1)); else n=0; fi
        if [ "$n" -ge $(( ${IDLE_MIN:-12} * 6 )) ]; then
          echo "STALL GUARD: killing train-$attempt $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
          pkill -USR1 -f "rx7q.py $A/cfg.json"; sleep 30; pkill -KILL -f "rx7q.py $A/cfg.json"; n=0
        fi
      done ) & SG=$!
  fi
  hp_stage "train-$attempt" "$(( $(hp_left) - 600 ))s" bash "$HPG/trun.sh" "$NGPU" rx7q.py "$A/cfg.json"
  [ -n "$SG" ] && kill "$SG" 2>/dev/null
  grep -h "^EPOCH\|^EVAL\|^STOP\|^RESUMED\|init_opt\|rank check\|Error\|error" "$RUN/logs/train-$attempt.log" | tail -n 30
  [ -e "$A/train/STOP" ] && break
done
kill "$WD" 2>/dev/null
if grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null; then
  echo "$NAME complete ($EPOCHS epochs)" | tee -a "$RUN/stages.txt"; touch "$A/DONE"
else
  echo "$NAME not complete: start the slot again to continue" | tee -a "$RUN/stages.txt"; exit 9
fi
cat "$RUN/stages.txt"
