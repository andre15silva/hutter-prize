#!/bin/bash
# Slot 28: one MLP-width arm of the size-frontier sweep, matched to the train-a recovery run (the control).
# The recovery's own cfg.json is the template (60-epoch b1 plan from warm_bf16, seed, loader permutations, evaluation
# epochs 4/16/32/48); the arm changes only name, out, init (= warm_bf16 resized by slot 05's mlp_resize.py: Fisher-
# saliency prune or function-preserving widen), overrides.d_mlp and stop_at. Control values: recovery result.json
# (e4 1.4063027, e16 1.3863909), eval0 1.408913.
# Variables (env file): ARM, D_MLP, INIT_OP (prune | widen), STOP_AT (16), GATE_* (gate28.py), WATCH_* (watch.py),
#   PKGROOT, STOP_MARGIN, WATCH_MODE (alarm), SAL (optional saliency npz; default: computed once on the full package
#   and shared by the prune arms through $HP_WORK/runs/28-size/full/fisher-warm_bf16.npz), SEED/WINIT/WSCALE (widen).
# Resumable: submitting the same slot again continues from the last saved epoch (a larger STOP_AT continues further).
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${ARM:?}" "${D_MLP:?}" "${INIT_OP:?}" "${STOP_AT:?}"
PKGROOT="${PKGROOT:-$HP_WORK/pkg/neif2-full}"
STATE="$HP_TRAIN/state/neif2-shipped"
WARM="$STATE/warm_bf16.tch"
CTL="$HP_WORK/runs/l0-train-a/recovery"
TEMPLATE="$CTL/cfg.json"
WATCH_REF="${WATCH_REF:-$CTL}"            # watch.py reads the control's top-level log.jsonl
L28="$HPG/slot28"
ROOT="$HP_WORK/runs/28-size/full"
A="$ROOT/arms/$ARM"; RUN="$A/jobs/$JOB"
SAL_SHARED="$ROOT/fisher-warm_bf16.npz"
export GATE_KIND="$INIT_OP"
source "$HPG/growth/lib.sh"
mkdir -p "$RUN/logs" "$A/init" "$A/watch"
T_END="$(hp_t_end)"; STOP_MARGIN="${STOP_MARGIN:-1200}"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
echo "arm $ARM d_mlp $D_MLP op $INIT_OP stop_at $STOP_AT; allocation ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
[ "$NGPU" = 4 ] || echo "WARNING: $NGPU GPUs; the control ran on 4 (same optimizer batch, different micro-batch split)" | tee -a "$RUN/stages.txt"
echo "$WATCH_REF" > "$A/watch/ref"
echo "$JOB" >> "$A/watch/owner"
LOCAL="/scratch/local/hp-28-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-28-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file" | tee -a "$RUN/stages.txt"; exit 5; }
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
R="$HP_PY $HPG/growth/mlp_resize.py"

# ---------------- init (once)
INIT="$A/init/init.tch"
if [ ! -s "$INIT" ]; then
  case "$INIT_OP" in
    widen) $R widen "$WARM" "$INIT.tmp" --d-new "$D_MLP" --seed "${SEED:-5}" --init "${WINIT:-random}" --scale "${WSCALE:-1}" \
             --meta "$A/init/resize.json" > "$A/init/resize.log" 2>&1 && mv "$INIT.tmp" "$INIT" ;;
    prune)
      if [ -z "${SAL:-}" ] && [ -s "$SAL_SHARED" ]; then SAL="$SAL_SHARED"; fi
      if [ -z "${SAL:-}" ]; then
        # saliency of every unit of the parent on the FULL package (128 packed micro-batches of 32,768 positions)
        hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/fisher.json" 'c["init"]="'"$WARM"'"; c["out"]="'"$A"'/init/fisher.npz"; c["n_micro"]=128; c["act_scales"]="'"$STATE"'/strict.tch"'
        hp_stage fisher 40m bash "$HPG/trun.sh" 1 "$HPG/growth/fisher_units.py" "$RUN/fisher.json" || exit 6
        SAL="$A/init/fisher.npz"
        # share with the other prune arm (nested unit sets); first writer wins
        if [ ! -s "$SAL_SHARED" ]; then cp "$SAL" "$SAL_SHARED.$JOB.tmp" && cp "$SAL.json" "$SAL_SHARED.json.$JOB.tmp" 2>/dev/null; \
          mv -n "$SAL_SHARED.$JOB.tmp" "$SAL_SHARED"; mv -n "$SAL_SHARED.json.$JOB.tmp" "$SAL_SHARED.json" 2>/dev/null; rm -f "$SAL_SHARED"*."$JOB".tmp; fi
      fi
      echo "saliency $SAL" | tee -a "$RUN/stages.txt"; sha256sum "$SAL" | tee "$A/init/saliency.sha256"
      $R prune "$WARM" "$INIT.tmp" --d-new "$D_MLP" --saliency "$SAL" --meta "$A/init/resize.json" > "$A/init/resize.log" 2>&1 \
        && mv "$INIT.tmp" "$INIT" ;;
    *) echo "unknown INIT_OP $INIT_OP"; exit 2 ;;
  esac
  [ -s "$INIT" ] || { echo "init failed" | tee -a "$RUN/stages.txt"; cat "$A/init/resize.log"; exit 6; }
  $R check "$WARM" "$INIT" --meta "$A/init/resize.json" --build > "$A/init/check.json" 2>&1 \
    || { echo "init check FAILED" | tee -a "$RUN/stages.txt"; cat "$A/init/check.json"; rm -f "$INIT"; exit 6; }
fi

# ---------------- run configuration (once; later jobs must use the identical file: it is the resume signature)
if [ ! -s "$A/cfg.json" ]; then
  E='c["name"]="s28_'"$ARM"'"; c["out"]="'"$A"'/train"; c["init"]="'"$INIT"'"; c["overrides"]["d_mlp"]='"$D_MLP"'; c["stop_at"]='"$STOP_AT"'; '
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

# ---------------- eval0 (once): the arm's start state on the full package (widen: must equal the control's 1.408913)
if [ ! -s "$A/eval0/result.json" ]; then
  hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/eval0.json" 'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["init_strict"]=True; c["name"]="s28_'"$ARM"'_eval0"; c["phase"]="bf16"; c["init"]="'"$INIT"'"; c["out"]="'"$RUN"'/eval0"; c["overrides"]["d_mlp"]='"$D_MLP"
  hp_stage eval0 40m bash "$HPG/trun.sh" "$NGPU" rx3a.py "$RUN/eval0.json" && mkdir -p "$A/eval0" && cp "$RUN/eval0/result.json" "$A/eval0/"
  "$HP_PY" "$L28/gate28.py" check "$A" --ref-log "$CTL/log.jsonl" --ref-result "$CTL/result.json" --stop > "$RUN/logs/gate28-eval0.log" 2>&1
  if [ -e "$A/train/STOP" ]; then echo "G0 failed at eval0: arm not trained" | tee -a "$RUN/stages.txt"; cat "$RUN/logs/gate28-eval0.log"; exit 7; fi
fi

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
  ( "$HP_PY" "$L28/gate28.py" sidecar "$A" --ref-log "$CTL/log.jsonl" --ref-result "$CTL/result.json" --stop \
      --interval 60 > "$RUN/logs/gate28-$attempt.log" 2>&1 ) & GS=$!
  hp_stage "train-$attempt" "$(( $(hp_left) - 600 ))s" bash "$HPG/trun.sh" "$NGPU" rx7q.py "$A/cfg.json"
  [ -n "$WS" ] && kill "$WS" 2>/dev/null
  [ -n "$GS" ] && kill "$GS" 2>/dev/null
  grep -h "^EPOCH\|^EVAL\|^STOP\|^RESUMED\|rank check\|Error\|error" "$RUN/logs/train-$attempt.log" | grep -v UserWarning | tail -n 30
  [ -e "$A/train/STOP" ] && break
done
kill "$WD" 2>/dev/null
"$HP_PY" "$HPG/growth/arm_curve.py" "$A" > "$A/curve.tsv" 2> "$RUN/logs/curve.log"; cat "$A/curve.tsv"
"$HP_PY" "$L28/gate28.py" check "$A" --ref-log "$CTL/log.jsonl" --ref-result "$CTL/result.json" > "$A/gate28-final.json" 2>&1
cat "$A/gate28-final.json"
# activation density of the stopped model (inference price of the sparse down projection), 16 micro-batches, once per epoch
EP="$("$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("epoch",""))' "$A/train/state/state.json" 2>/dev/null)"
if [ -n "$EP" ] && [ ! -s "$A/density-e$EP.npz.json" ] && [ "$(hp_left)" -gt 900 ]; then
  hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/density.json" 'c["init"]="'"$A"'/train/state/model.tch"; c["out"]="'"$A"'/density-e'"$EP"'.npz"; c["n_micro"]=16; c["act_scales"]="'"$STATE"'/strict.tch"; c["overrides"]["d_mlp"]='"$D_MLP"
  hp_stage density 12m bash "$HPG/trun.sh" 1 "$HPG/growth/fisher_units.py" "$RUN/density.json"
fi
cat "$RUN/stages.txt"
