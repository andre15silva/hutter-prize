#!/bin/bash
# Slot 40: upstream's final low-LR stage (chain/07_fp32.json, rx3a.py phase fp32) on a finished slot-04 QAT arm.
# Bound with  bash harness/gpu/fp32fin/bind40.sh <slot> fp32fin/fp32fin.sh <env file>.
#
# The arm = 07_fp32.json verbatim (phase fp32 = int4 weights / int8 activations in fp32 arithmetic, flex attention;
# lr 1e-7, cosine to x1e-8 over the PLAN, no warm-up, a fresh Muon(0.95, wd 0.1)/AdamW(0.95/0.99, wd 0.01) optimizer,
# quantizer scales trained by AdamW (LSQ gradient), no scale re-initialisation, no size term), changed only in:
# name/out, init (= the parent arm's final QAT state), mixed (= the parent's grid file), eval_every 1 (rx3a's full
# strict eval at every epoch end), eval false (no duplicate final eval) and stop_after_epochs (rx3a_stop.py: leave
# after epoch STOP of the PLAN-epoch cosine plan). Not resumable (rx3a has no resume): a lost job restarts from zero.
#
# Env: ARM; PARENT_ARM (dir with train/model.tch, init/mixed_q7.npz; or INIT_MODEL / MIXED explicitly); PKGROOT; PLAN (16); STOP (2); LR (1e-7);
#      FINAL_MULT (1e-8); NGPU; WATCH_REF (optional)
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${ARM:?}" "${PARENT_ARM:?}" "${PKGROOT:?}"
PLAN="${PLAN:-16}"; STOP="${STOP:-2}"; LR="${LR:-1e-7}"; FINAL_MULT="${FINAL_MULT:-1e-8}"
# slot 80: own run tree (slot 40: runs/40-fp32/$ARM)
A="$HP_WORK/runs/${FIN_RUNS:-80-bundle}/$ARM"; RUN="$A/jobs/$JOB"
source "$HPG/qgap/lib.sh"
mkdir -p "$RUN/logs" "$A/watch"
T_END="$(hp_t_end)"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
echo "arm $ARM parent $PARENT_ARM plan $PLAN stop $STOP lr $LR final_mult $FINAL_MULT ngpu $NGPU; allocation ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
LOCAL="/scratch/local/hp-40-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-40-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file" | tee -a "$RUN/stages.txt"; exit 5; }
M0="${INIT_MODEL:-$PARENT_ARM/train/model.tch}"; NPZ="${MIXED:-$PARENT_ARM/init/mixed_q7.npz}"
[ -s "$M0" ] && [ -s "$NPZ" ] || { echo "parent $M0 / $NPZ missing" | tee -a "$RUN/stages.txt"; exit 6; }
[ -e "$A/DONE" ] && { echo "arm $ARM already done" | tee -a "$RUN/stages.txt"; exit 0; }
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5

# configuration (rewritten each start: the run is not resumable)
rm -rf "$A/train"; mkdir -p "$A/train" "$A/init"
sha256sum "$M0" "$NPZ" > "$A/init/parent.sha256"
E='c["name"]="s40_'"$ARM"'"; c["out"]="'"$A"'/train"; c["init"]="'"$M0"'"; c["mixed"]="'"$NPZ"'"; '
E="$E"'c["epochs"]='"$PLAN"'; c["lr"]='"$LR"'; c["final_mult"]='"$FINAL_MULT"'; c["eval_every"]=1; c["eval"]=False; c["stop_after_epochs"]='"$STOP"'; '
hp_cfg "$HP_T3/chain/07_fp32.json" "$A/cfg.json" "$E" || exit 6
cp "$HP_T3/chain/07_fp32.json" "$A/template.json"; cp "$A/cfg.json" "$RUN/cfg.json"
[ -n "${SLURM_JOB_ID:-}" ] && echo "$SLURM_JOB_ID" >> "$A/watch/owner"
[ -n "${WATCH_REF:-}" ] && echo "$WATCH_REF" > "$A/watch/ref"
WS=""
if [ "${WATCH_SIDECAR:-1}" = 1 ] && [ -s "$HP_REPO/harness/gpu/watch/watch.py" ]; then
  ( cd "$A" && WATCH_OCC_PY="$HP_PY" "$HP_PY" "$HP_REPO/harness/gpu/watch/watch.py" sidecar "$A" ${WATCH_REF:+--ref "$WATCH_REF"} \
      --interval 60 --mode "${WATCH_MODE:-alarm}" > "$RUN/logs/watch.log" 2>&1 ) & WS=$!
fi
hp_stage train-1 "$(( $(hp_left) - ${TRAIN_RESERVE_S:-300} ))s" bash "$HPG/trun.sh" "$NGPU" "$HPG/fp32fin/rx3a_stop.py" "$A/cfg.json"
[ -n "$WS" ] && kill "$WS" 2>/dev/null
grep -h "^EVAL\|STATE saved\|rank check\|loaded\|mixed precision\|Error\|error" "$RUN/logs/train-1.log" | tail -n 30
# final model of the arm = the epoch-STOP milestone (rx3a saves model.tch again after the loop: identical state)
if [ -s "$A/train/milestones/e$(printf %04d "$STOP")/model.tch" ]; then
  echo "arm $ARM complete: $STOP of $PLAN epochs" | tee -a "$RUN/stages.txt"; touch "$A/DONE"
else
  echo "arm $ARM NOT complete" | tee -a "$RUN/stages.txt"
fi
"$HP_PY" -c 'import json,sys; [print("EVAL e%d %.10f n %d" % (e["epoch"], e["bits_per_tok"], e["n_scored"])) for e in json.load(open(sys.argv[1]))["evals"]]' "$A/train/result.json" | tee -a "$RUN/stages.txt"
cat "$RUN/stages.txt"
