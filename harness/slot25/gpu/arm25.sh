#!/bin/bash
# Slot 25: one looped-depth arm, matched to the train-a recovery run (the control): the recovery's own cfg.json is the
# template (60-epoch b1 plan from warm_bf16, seed, loader permutations, eval epochs 4/16/32/48), changed only in name,
# out, init (= warm_bf16 + loop parameters with gates 0: the start function is the control's, bit for bit), stop_at,
# and the "loop25" key (extra passes). Control values: recovery result.json (e4 1.4063027, e16 1.3863909).
# Variables (env file): ARM, OPS (loop25 spec), GSCALE (10), LOOP_CKPT (1: activation checkpointing of the extra passes
# only, so the arm fits the 40-GB cards the control used), STOP_AT (16), PKGROOT, STOP_MARGIN, WATCH_MODE (alarm).
# Resumable: submitting the same slot again continues from the last saved epoch.
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${ARM:?}" "${OPS:?}" "${STOP_AT:?}"
GSCALE="${GSCALE:-10}"
LOOP_CKPT="${LOOP_CKPT:-1}"; [ "$LOOP_CKPT" = 1 ] && LOOP_CKPT_PY=True || LOOP_CKPT_PY=False   # checkpoint the extra passes (40-GB cards)
PKGROOT="${PKGROOT:-$HP_WORK/pkg/neif2-full}"
WARM="$HP_TRAIN/state/neif2-shipped/warm_bf16.tch"
CTL="$HP_WORK/runs/l0-train-a/recovery"
TEMPLATE="$CTL/cfg.json"
WATCH_REF="${WATCH_REF:-$HP_WORK/runs/20-reach/ref-recovery}"     # shim: <ref>/train/log.jsonl -> recovery log.jsonl
L25="$HPG/slot25"
A="$HP_WORK/runs/25-loop/full/$ARM"; RUN="$A/jobs/$JOB"
source "$L25/lib.sh"
mkdir -p "$RUN/logs" "$A/init" "$A/watch"
T_END="$(hp_t_end)"; STOP_MARGIN="${STOP_MARGIN:-1200}"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
echo "arm $ARM ops '$OPS' gscale $GSCALE stop_at $STOP_AT; allocation ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
[ "$NGPU" = 4 ] || echo "WARNING: $NGPU GPUs; the control ran on 4 (same optimizer batch, but a different micro-batch split)" | tee -a "$RUN/stages.txt"
echo "$WATCH_REF" > "$A/watch/ref"
echo "$JOB" >> "$A/watch/owner"
LOCAL="/scratch/local/hp-25-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-25-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file" | tee -a "$RUN/stages.txt"; exit 5; }
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5

# ---------------- init (once): parent + loop parameters (gates 0, depth queries copied from the source sub-layers)
INIT="$A/init/init.tch"
if [ ! -s "$INIT" ]; then
  ( cd "$HP_T3/tree" && "$HP_PY" "$L25/loop25.py" init "$WARM" "$INIT.tmp" --ops "$OPS" ) > "$A/init/init.log" 2>&1 \
    && mv "$INIT.tmp" "$INIT" && mv "$INIT.tmp.json" "$INIT.json"
  [ -s "$INIT" ] || { echo "init failed" | tee -a "$RUN/stages.txt"; cat "$A/init/init.log"; exit 6; }
fi
# ---------------- run configuration (once; later jobs must use the identical file: it is the resume signature)
if [ ! -s "$A/cfg.json" ]; then
  E='c["name"]="l25_'"$ARM"'"; c["out"]="'"$A"'/train"; c["init"]="'"$INIT"'"; c["stop_at"]='"$STOP_AT"'; c["loop25"]={"ops": "'"$OPS"'", "gscale": '"$GSCALE"', "ckpt": '"$LOOP_CKPT_PY"'}; '
  hp_cfg "$TEMPLATE" "$A/cfg.tmp" "$E" && mv "$A/cfg.tmp" "$A/cfg.json"
fi
# stop_at is not part of rx7q's resume signature: a later job with a larger STOP_AT continues the same arm
"$HP_PY" - "$A/cfg.json" "$STOP_AT" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); s = int(sys.argv[2])
if c.get("stop_at") != s:
    print("stop_at %s -> %d" % (c.get("stop_at"), s)); c["stop_at"] = s
    json.dump(c, open(sys.argv[1], "w"), indent=1)
PY
cp "$A/cfg.json" "$RUN/cfg.json"

# ---------------- train (rx7q resumes from $A/train/state when it exists), with the watcher and the early gates
rm -f "$A/train/STOP"
( S=$(( $(hp_left) - STOP_MARGIN )); [ "$S" -gt 0 ] && sleep "$S"; mkdir -p "$A/train"; touch "$A/train/STOP" ) & WD=$!
for attempt in 1 2 3; do
  grep -q "STOP at epoch $STOP_AT" "$A"/jobs/*/logs/train-*.log 2>/dev/null && break
  [ -e "$A/train/STOP" ] && break
  [ "$(hp_left)" -gt $(( STOP_MARGIN / 2 + 600 )) ] || break
  WS=""; GS=""
  if [ "${WATCH_SIDECAR:-1}" = 1 ] && [ -s "$HPG/watch/watch.py" ]; then
    ( cd "$A" && WATCH_OCC_PY="$HP_PY" "$HP_PY" "$HPG/watch/watch.py" sidecar "$A" --ref "$WATCH_REF" \
        --interval 60 --mode "${WATCH_MODE:-alarm}" > "$RUN/logs/watch-$attempt.log" 2>&1 ) & WS=$!
  fi
  ( "$HP_PY" "$L25/gate25.py" sidecar "$A" --ref-log "$CTL/log.jsonl" --ref-result "$CTL/result.json" --stop \
      --interval 60 > "$RUN/logs/gate25-$attempt.log" 2>&1 ) & GS=$!
  hp_stage "train-$attempt" "$(( $(hp_left) - 600 ))s" bash "$HPG/trun.sh" "$NGPU" "$L25/rx7q_loop.py" "$A/cfg.json"
  [ -n "$WS" ] && kill "$WS" 2>/dev/null
  [ -n "$GS" ] && kill "$GS" 2>/dev/null
  grep -h "^EPOCH\|^EVAL\|^STOP\|^RESUMED\|loop25\|rank check\|Error\|error" "$RUN/logs/train-$attempt.log" | grep -v UserWarning | tail -n 30
  [ -e "$A/train/STOP" ] && break
done
kill "$WD" 2>/dev/null
"$HP_PY" "$L25/gate25.py" check "$A" --ref-log "$CTL/log.jsonl" --ref-result "$CTL/result.json" > "$A/gate25-final.json" 2>&1
cat "$A/gate25-final.json"
cat "$RUN/stages.txt"
