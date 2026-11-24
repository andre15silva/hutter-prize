#!/bin/bash
# Slot 38: one full-scale prune arm matched to the train-a recovery run (as slot 28's arms): the recovery's own
# cfg.json (60-epoch b1 plan from warm_bf16, lr 5e-4, seed, loader permutations, evals 4/16/...) with only name,
# out, stop_at and "_slot38": {"spec"} changed; the removal is applied by rx7q_prune38.py after warm_bf16 is loaded.
# Control values: recovery result.json (e4 1.4063027, e16 1.3863909).
# Env: ARM, SPEC, STOP_AT, STOP_MARGIN (s, default 900), WATCH_MODE (alarm). Resumable (same slot again continues).
set -uo pipefail
HPG="${HPG:?run through the bound launcher}"; L33="${L33:?}"; L38="${L38:?}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${ARM:?}" "${SPEC:?}" "${STOP_AT:?}"
CTL="$HP_WORK/runs/l0-train-a/recovery"
A="$HP_WORK/runs/38-prune/full/$ARM"; RUN="$A/jobs/$JOB"; mkdir -p "$RUN/logs" "$A/watch"
hp_t_end() {
  local E=""
  if [ -n "${SLURM_JOB_ID:-}" ]; then E="$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null | head -1)"; [ -n "$E" ] && E="$(date -d "$E" +%s 2>/dev/null || true)"; fi
  [ -n "$E" ] && echo "$E" || echo $(( $(date +%s) + 2 * 3600 ))
}
T_END="$(hp_t_end)"; STOP_MARGIN="${STOP_MARGIN:-900}"
date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv
NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"
echo "arm $ARM spec $SPEC stop_at $STOP_AT gpus $NGPU ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
[ "$NGPU" = 4 ] || echo "WARNING: $NGPU GPUs; the control ran on 4" | tee -a "$RUN/stages.txt"
LOCAL="/scratch/local/hp-38-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-38-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
t0=$(date +%s)
STAGE_STREAMS=12 bash "$HPG/stage_pkg.sh" "$HP_WORK/pkg/neif2-full" "$LOCAL/pkg" copy > "$RUN/logs/stage.log" 2>&1 \
  || { echo "staging failed" | tee -a "$RUN/stages.txt"; tail "$RUN/logs/stage.log"; exit 5; }
echo "STAGE wall_s=$(( $(date +%s) - t0 ))" | tee -a "$RUN/stages.txt"
"$HP_PY" - "$CTL/cfg.json" "$A/cfg.json" "$ARM" "$SPEC" "$STOP_AT" "$A/train" "$CTL" <<'PY' || exit 6
import json, os, sys
src, dst, arm, spec, stop, out, ctl = sys.argv[1:]
c = json.load(open(src))
c.update(name="s38_full_" + arm, out=out, stop_at=int(stop))
c["_slot38"] = {"spec": spec, "control": ctl}
if os.path.exists(dst):
    old = json.load(open(dst))
    old["stop_at"] = c["stop_at"]                      # stop_at is not part of rx7q's resume signature
    if old != c:
        raise SystemExit("refusing: %s differs" % dst)
json.dump(c, open(dst, "w"), indent=1)
PY
cp "$A/cfg.json" "$RUN/cfg.json"
echo "$CTL" > "$A/watch/ref"; echo "$JOB" >> "$A/watch/owner"
echo "gate33.py --kind damaged (slot 38 pre-registered e4 lines in board/log.md)" > "$A/watch/own_gates"
rm -f "$A/train/STOP"
( while [ "$(date +%s)" -lt $(( T_END - STOP_MARGIN )) ]; do sleep 20; done; mkdir -p "$A/train"; touch "$A/train/STOP" ) & WD=$!
( export WATCH_OCC_PY="$HP_PY"; exec "$HP_PY" "$HPG/watch/watch.py" sidecar "$A" --ref "$CTL" --interval 60 --mode "${WATCH_MODE:-alarm}" ) > "$RUN/logs/watch.log" 2>&1 & WS=$!
( exec "$HP_PY" "$L33/gate33.py" sidecar "$A" --kind damaged --ref "$CTL" --interval 60 ) > "$RUN/logs/gate33.log" 2>&1 & GS=$!
n=1; while [ -e "$RUN/logs/train-$n.log" ]; do n=$(( n + 1 )); done
timeout --signal=TERM --kill-after=120 $(( T_END - $(date +%s) - 120 )) bash "$HPG/trun.sh" "$NGPU" "$L38/rx7q_prune38.py" "$A/cfg.json" > "$RUN/logs/train-$n.log" 2>&1
echo "train exit=$? $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
kill "$WS" "$GS" "$WD" 2>/dev/null
grep -h "^prune38\|^EPOCH\|^EVAL\|^STOP\|RESUMED\|rank check\|Error" "$RUN/logs/train-$n.log" | grep -v UserWarning | tail -n 30 | tee -a "$RUN/stages.txt"
echo "job $JOB finished $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
