#!/bin/bash
# Slot 33: run a set of small ladder arms concurrently on the GPUs of one allocation (several per GPU: a rung model
# uses a few % of an A100, so one process per GPU would waste it). Called by ladder33.sh (one call per step).
#
# Env: SET (set file), LOCAL (node-local dir holding the staged packages $LOCAL/<name>, made by ladder33.sh),
#      PER_GPU (arms per GPU, default 4), T_END (allocation end, epoch s), STOP_MARGIN (s before T_END at which every
#      arm gets train/STOP, default 900), WATCH_MODE (alarm), HPG / L33 (snapshots), RUN (job run dir).
# Set file, one arm per line ('#' comments):  <arm_dir> <cfg.json> <script> <ref_arm_dir|-> <kind> [KEY=VAL ...]
#   script: rx7q.py (in $HP_T3/tree) or @L33/<wrapper> (e.g. @L33/rx7q_tie33.py); KEY=VAL go to its env, and
#   PKGNAME=<name> selects the staged package $LOCAL/<name>.
#   kind: scratch | ft | damaged (gate33.py kill lines; damaged also writes watch/own_gates, so the watcher's
#   loss-vs-reference rules are off for it and gate33's pre-registered lines apply).
# Each arm: <arm>/cfg.json (copied once; later jobs must use the identical file: it is rx7q's resume signature),
#   <arm>/train/ (rx7q out: log.jsonl, state/, result.json), <arm>/jobs/<job>/logs/train-N.log, <arm>/watch/
#   (owner, ref, watcher + gate33 output). Resumable: a later job with the same set continues unfinished arms.
set -uo pipefail
: "${HPG:?}" "${L33:?}" "${SET:?}" "${LOCAL:?}" "${T_END:?}" "${RUN:?}"
JOB="${SLURM_JOB_ID:-manual$$}"
PER_GPU="${PER_GPU:-4}"; STOP_MARGIN="${STOP_MARGIN:-900}"
NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
TAG="$(basename "$SET" .txt)"
echo "STEP $TAG: set $SET gpus $NGPU per_gpu $PER_GPU $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
cp "$SET" "$RUN/set-$TAG.txt"
rm -f "$RUN/STOPALL"
# graceful end: every arm of this set stops at its next epoch boundary (state saved) before the allocation ends
# (not 'awk | grep -q': under pipefail grep's early exit SIGPIPEs awk once the set exceeds ~4 KB -> false "no arms")
if [ -z "$(awk '!/^#/ && NF>=2' "$SET")" ]; then echo "STEP $TAG: no arms" | tee -a "$RUN/stages.txt"; exit 0; fi
# (a polling loop, not one long sleep: killing the subshell at the end must leave nothing behind that could still fire)
( while [ "$(date +%s)" -lt $(( T_END - STOP_MARGIN )) ]; do sleep 20; done; touch "$RUN/STOPALL"
  awk '!/^#/ && NF>=2 {print $1}' "$SET" | while read -r a; do mkdir -p "$a/train"; touch "$a/train/STOP"; done ) & WD=$!

run_arm() {   # run_arm <gpu> <port> <arm> <cfg> <script> <ref> <kind> [KEY=VAL ...]
  local gpu=$1 port=$2 arm=$3 cfg=$4 sc=$5 ref=$6 kind=$7; shift 7
  sc="${sc/#@L33/$L33}"
  local L="$arm/jobs/$JOB/logs"; mkdir -p "$L" "$arm/watch" "$arm/train"
  if [ -s "$arm/cfg.json" ]; then cmp -s "$cfg" "$arm/cfg.json" || { echo "REFUSED $arm: cfg differs from $arm/cfg.json" | tee -a "$RUN/stages.txt"; return 3; }
  else cp "$cfg" "$arm/cfg.json"; fi
  if "$HP_PY" "$L33/arm_done.py" "$arm" > "$L/done-check.txt" 2>&1; then echo "ARM $arm already done" >> "$RUN/stages.txt"; return 0; fi
  local pk="" kv extra=()
  for kv in "$@"; do case "$kv" in PKGNAME=*) pk="$LOCAL/${kv#PKGNAME=}" ;; *) extra+=("$kv") ;; esac; done
  [ -n "$pk" ] || pk="$LOCAL/pkg"
  [ -s "$pk/STAGED" ] || { echo "ARM $arm: package $pk not staged" | tee -a "$RUN/stages.txt"; return 5; }
  if [ -s "$arm/LOCK" ]; then
    local lj; lj=$(cat "$arm/LOCK")
    if [ "$lj" != free ] && [ "$lj" != "$JOB" ] && squeue -h -j "$lj" -t RUNNING 2>/dev/null | grep -q .; then
      echo "ARM $arm locked by running job $lj: skipped" | tee -a "$RUN/stages.txt"; return 4; fi
  fi
  # an arm written to in the last 10 min by another job (e.g. one started before LOCK files existed) is left alone
  local lg="$arm/train/log.jsonl"
  if [ -e "$lg" ] && [ ! -e "$arm/LOCK" ] && [ $(( $(date +%s) - $(stat -c %Y "$lg") )) -lt 600 ]; then
    echo "ARM $arm looks active (log.jsonl written < 10 min ago): skipped" | tee -a "$RUN/stages.txt"; return 4; fi
  echo "$JOB" > "$arm/LOCK"
  echo "$JOB" >> "$arm/watch/owner"
  [ "$ref" != "-" ] && echo "$ref" > "$arm/watch/ref"
  [ "$kind" = damaged ] && echo "gate33.py --kind damaged" > "$arm/watch/own_gates"
  [ -e "$RUN/STOPALL" ] || rm -f "$arm/train/STOP"
  ( exec "$HP_PY" "$L33/gate33.py" sidecar "$arm" --kind "$kind" --ref "$ref" --interval 60 > "$L/gate33.log" 2>&1 ) & local gs=$!
  local ws=""
  if [ -s "$HPG/watch/watch.py" ]; then
    if [ "$ref" != "-" ]; then
      ( export WATCH_OCC_PY="$HP_PY"; exec "$HP_PY" "$HPG/watch/watch.py" sidecar "$arm" --ref "$ref" --interval 60 --mode "${WATCH_MODE:-alarm}" > "$L/watch.log" 2>&1 ) & ws=$!
    else
      ( export WATCH_OCC_PY="$HP_PY"; exec "$HP_PY" "$HPG/watch/watch.py" sidecar "$arm" --interval 60 --mode "${WATCH_MODE:-alarm}" > "$L/watch.log" 2>&1 ) & ws=$!
    fi
  fi
  local t0=$(date +%s) n=1
  while [ -e "$L/train-$n.log" ]; do n=$(( n + 1 )); done
  env ${extra[@]+"${extra[@]}"} PKG="$pk" TFT_DATA_DIR="$pk" PK_DUMP_DIR="$pk" CUDA_VISIBLE_DEVICES="$gpu" HP_PORT="$port" \
    TRITON_CACHE_DIR="$LOCAL/cache/triton" TORCHINDUCTOR_CACHE_DIR="$LOCAL/cache/inductor" \
    timeout --signal=TERM --kill-after=120 $(( T_END - $(date +%s) - 120 )) bash "$HPG/trun.sh" 1 "$sc" "$arm/cfg.json" > "$L/train-$n.log" 2>&1
  local rc=$?
  [ -n "$ws" ] && kill "$ws" 2>/dev/null
  kill "$gs" 2>/dev/null
  echo free > "$arm/LOCK"     # released: any job (this one's retry pass or another) may continue the arm
  echo "ARM $arm gpu $gpu exit=$rc wall_s=$(( $(date +%s) - t0 )) $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
  grep -h "^EPOCH\|^EVAL\|^STOP\|RESUMED\|Error\|error" "$L/train-$n.log" | grep -v UserWarning | tail -n 3
  return $rc
}

# simple scheduler: NGPU x PER_GPU concurrent arms, filled in set order; gpu = slot mod NGPU. Two passes: the second
# retries arms that failed in the first (e.g. a CUDA OOM while several arms autotune at once); done arms are skipped.
NSLOT=$(( NGPU * PER_GPU )); declare -A SLOTPID
for pass in 1 2; do
[ "$pass" = 2 ] && { P=$(for s in "${!SLOTPID[@]}"; do echo "${SLOTPID[$s]}"; done); [ -n "$P" ] && wait $P 2>/dev/null; echo "PASS 2 (retry) $TAG" >> "$RUN/stages.txt"; }
while read -r arm cfg sc ref kind rest; do
  case "$arm" in ''|'#'*) continue ;; esac
  [ -e "$RUN/STOPALL" ] && break
  while :; do
    for s in $(seq 0 $(( NSLOT - 1 ))); do
      p="${SLOTPID[$s]:-}"
      if [ -z "$p" ] || ! kill -0 "$p" 2>/dev/null; then free=$s; break 2; fi
    done
    sleep 10
  done
  gpu=$(( free % NGPU )); port=$(( 20000 + (${SLURM_JOB_ID:-$$} % 1000) * 32 + free ))
  mkdir -p "$LOCAL/cache/triton" "$LOCAL/cache/inductor"
  # shellcheck disable=SC2086
  run_arm "$gpu" "$port" "$arm" "$cfg" "$sc" "$ref" "$kind" $rest < /dev/null & SLOTPID[$free]=$!
  sleep 5
done < "$SET"
done
P=$(for s in "${!SLOTPID[@]}"; do echo "${SLOTPID[$s]}"; done); [ -n "$P" ] && wait $P 2>/dev/null
kill "$WD" 2>/dev/null
echo "STEP $TAG finished $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
