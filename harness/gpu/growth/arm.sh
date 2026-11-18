#!/bin/bash
# Slot 05: ONE arm of the matched width experiment (bf16 fine-tune with upstream's rx7q.py), resumable.
# Bound with  bash harness/gpu/growth/bind05.sh <slot> growth/arm.sh <env file>  (the env file sets the variables below;
# examples in harness/gpu/growth/arms/*.env). Starting the same slot again (same or a later job) continues the arm.
#
# Variables (env file):
#   ARM        name of the arm (directory $HP_WORK/runs/05-growth/$TAG/$ARM)
#   TAG        package tag for the directory (c40 | full)
#   PKGROOT    package root ($HP_WORK/pkg/neif2-c40 | $HP_WORK/pkg/neif2-full)
#   D_MLP      MLP width of this arm (1024 = control)
#   INIT_OP    none | widen | prune | graft
#   PARENT     start state for none/widen/prune (default: the de-quantized shipped weights, warm_bf16.tch: the init of
#              the train-a recovery run, i.e. of the control)
#   TEMPLATE   run configuration to copy (default: chain/01_b1_bf16.json). For arms matched to the recovery run use
#              $HP_WORK/runs/l0-train-a/recovery/cfg.json: then EVERYTHING except name/out/init/d_mlp is the control's
#              (epochs, eval_epochs, schedule, seed, compile, fastmuon); EPOCHS/EVAL_EPOCHS must then be left unset.
#   EPOCHS, EVAL_EPOCHS   plan length and in-run evaluation epochs (python list), only if TEMPLATE has none
#   SAL        saliency npz for prune (default: computed here on the staged package, fisher_units.py, 64 x 65,536)
#   SEED, WINIT, WSCALE  widen: seed (5), init of the new up rows (random | copy), their norm / median row norm (1)
#   GRAFT_FROM rx7q state dir (e.g. $HP_WORK/runs/l0-train-a/recovery/milestones/e0030) for INIT_OP=graft: the arm
#              resumes the control's own plan from that epoch at the new width (TEMPLATE must be the control's cfg)
#   NGPU       ranks (default: all visible GPUs). The micro-batch cannot be reduced: the paket loader needs it >= the
#              longest document (131,038 rows); a width that does not fit into 40 GB needs 80 GB (-C fat) nodes
#   STOP_MARGIN seconds before the allocation ends at which rx7q is asked to stop at the next epoch end (default 2400)
# Stages: stage (package -> /scratch/local), init (once), cfg (once, $A/cfg.json is then fixed), eval0 (once: the
# arm's start state, 0 epochs; for widen = function preservation on this package), train (rx7q, state every epoch,
# milestones every 10), curve ($A/curve.tsv via arm_curve.py).
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${ARM:?}" "${TAG:?}" "${D_MLP:?}" "${INIT_OP:?}"
PKGROOT="${PKGROOT:-$HP_WORK/pkg/neif2-c40}"
STATE="$HP_TRAIN/state/neif2-shipped"
PARENT="${PARENT:-$STATE/warm_bf16.tch}"
TEMPLATE="${TEMPLATE:-$HP_T3/chain/01_b1_bf16.json}"
A="$HP_WORK/runs/05-growth/$TAG/$ARM"; RUN="$A/jobs/$JOB"
source "$HPG/growth/lib.sh"
mkdir -p "$RUN/logs" "$A/init"
T_END="$(hp_t_end)"; STOP_MARGIN="${STOP_MARGIN:-2400}"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
echo "arm $ARM d_mlp $D_MLP op $INIT_OP pkg $PKGROOT template $TEMPLATE; allocation ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
LOCAL="/scratch/local/hp-05-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-05-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file" | tee -a "$RUN/stages.txt"; exit 5; }
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
R="$HP_PY $HPG/growth/mlp_resize.py"

# ---------------- init (once)
INIT="$A/init/init.tch"
if [ "$INIT_OP" = graft ]; then
  : "${GRAFT_FROM:?}"
  # the source milestone may still be written by the control's own job: wait for it (at most GRAFT_WAIT s)
  W0=$(date +%s); until [ -s "$GRAFT_FROM/state.json" ] || [ $(( $(date +%s) - W0 )) -gt "${GRAFT_WAIT:-0}" ]; do sleep 30; done
  [ -s "$GRAFT_FROM/state.json" ] || { echo "no milestone $GRAFT_FROM" | tee -a "$RUN/stages.txt"; exit 6; }
  if [ ! -d "$A/train/state" ] && [ ! -d "$A/train/state.old" ]; then
    if [ "$D_MLP" -lt 1024 ] && [ -z "${SAL:-}" ]; then
      hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/fisher.json" 'c["init"]="'"$GRAFT_FROM"'/model.tch"; c["out"]="'"$A"'/init/fisher.npz"; c["n_micro"]=128; c["act_scales"]="'"$STATE"'/strict.tch"'
      hp_stage fisher 30m bash "$HPG/trun.sh" 1 "$HPG/growth/fisher_units.py" "$RUN/fisher.json" || exit 6
      SAL="$A/init/fisher.npz"
    fi
    mkdir -p "$A/train"
    $R graft "$GRAFT_FROM" "$A/train/state" --d-new "$D_MLP" --seed "${SEED:-5}" --init "${WINIT:-random}" ${SAL:+--saliency "$SAL"} \
      2>&1 | tee "$RUN/logs/graft.log"
    [ -s "$A/train/state/resize.json" ] || { echo "graft failed" | tee -a "$RUN/stages.txt"; exit 6; }
    cp "$A/train/state/resize.json" "$A/init/resize.json"
    # rx7q loads `init` strictly BEFORE it resumes: it must have the arm's width (the resumed state replaces it)
    cp "$A/train/state/model.tch" "$A/init/init.tch"
  fi
elif [ ! -s "$INIT" ]; then
  case "$INIT_OP" in
    none)  cp "$PARENT" "$INIT.tmp" && mv "$INIT.tmp" "$INIT" ;;
    widen) $R widen "$PARENT" "$INIT.tmp" --d-new "$D_MLP" --seed "${SEED:-5}" --init "${WINIT:-random}" --scale "${WSCALE:-1}" --meta "$A/init/resize.json" && mv "$INIT.tmp" "$INIT" ;;
    prune)
      if [ -z "${SAL:-}" ]; then
        hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/fisher.json" 'c["init"]="'"$PARENT"'"; c["out"]="'"$A"'/init/fisher.npz"; c["n_micro"]=128; c["act_scales"]="'"$STATE"'/strict.tch"'
        hp_stage fisher 30m bash "$HPG/trun.sh" 1 "$HPG/growth/fisher_units.py" "$RUN/fisher.json" || exit 6
        SAL="$A/init/fisher.npz"
      fi
      $R prune "$PARENT" "$INIT.tmp" --d-new "$D_MLP" --saliency "$SAL" --meta "$A/init/resize.json" && mv "$INIT.tmp" "$INIT" ;;
    *) echo "unknown INIT_OP $INIT_OP"; exit 2 ;;
  esac
  [ -s "$INIT" ] || { echo "init failed" | tee -a "$RUN/stages.txt"; exit 6; }
  [ "$INIT_OP" != none ] && { $R check "$PARENT" "$INIT" --meta "$A/init/resize.json" --build > "$A/init/check.json" 2>&1 \
    || { echo "init check FAILED" | tee -a "$RUN/stages.txt"; exit 6; }; }
fi

# ---------------- run configuration (once; later jobs must use the identical file: it is the resume signature)
if [ ! -s "$A/cfg.json" ]; then
  E='c["name"]="g05_'"$ARM"'"; c["out"]="'"$A"'/train"; c["overrides"]["d_mlp"]='"$D_MLP"'; c["keep_every"]=10; c["state_every"]=1; c.pop("stop_step", None); '
  E="$E"'c["init"]="'"$INIT"'"; '
  [ "$INIT_OP" = graft ] && E="$E"'c["plan_transition"]=["overrides", "init"]; '
  [ -n "${EPOCHS:-}" ] && E="$E"'c["epochs"]='"$EPOCHS"'; '
  [ -n "${EVAL_EPOCHS:-}" ] && E="$E"'c["eval_epochs"]='"$EVAL_EPOCHS"'; '
  hp_cfg "$TEMPLATE" "$A/cfg.tmp" "$E" && mv "$A/cfg.tmp" "$A/cfg.json"
  cp "$TEMPLATE" "$A/template.json"
fi
cp "$A/cfg.json" "$RUN/cfg.json"
EPOCHS_PLAN="$("$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["epochs"])' "$A/cfg.json")"

# ---------------- eval0 (once): the arm's start state on this package
if [ ! -s "$A/eval0/result.json" ]; then
  E0="$INIT"; [ "$INIT_OP" = graft ] && E0="$A/train/state/model.tch"
  hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/eval0.json" 'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["init_strict"]=True; c["name"]="g05_'"$ARM"'_eval0"; c["phase"]="bf16"; c["init"]="'"$E0"'"; c["out"]="'"$RUN"'/eval0"; c["overrides"]["d_mlp"]='"$D_MLP"
  hp_stage eval0 90m bash "$HPG/trun.sh" "$NGPU" rx3a.py "$RUN/eval0.json" && mkdir -p "$A/eval0" && cp "$RUN/eval0/result.json" "$A/eval0/"
  [ "$INIT_OP" = graft ] && [ -s "$A/eval0/result.json" ] && "$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["epoch"])' "$A/init/resize.json" > "$A/eval0/EPOCH"
fi

# ---------------- train (rx7q resumes from $A/train/state when it exists)
rm -f "$A/train/STOP"
( S=$(( $(hp_left) - STOP_MARGIN )); [ "$S" -gt 0 ] && sleep "$S"; mkdir -p "$A/train"; touch "$A/train/STOP" ) & WD=$!
for attempt in 1 2 3; do
  grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null && break
  [ "$(hp_left)" -gt $(( STOP_MARGIN / 2 + 600 )) ] || break
  hp_stage "train-$attempt" "$(( $(hp_left) - 600 ))s" bash "$HPG/trun.sh" "$NGPU" rx7q.py "$A/cfg.json"
  grep -h "^EPOCH\|^EVAL\|^STOP\|^RESUMED\|PLAN TRANSITION\|rank check\|Error\|error" "$RUN/logs/train-$attempt.log" | tail -n 30
  [ -e "$A/train/STOP" ] && break
done
kill "$WD" 2>/dev/null
"$HP_PY" "$HPG/growth/arm_curve.py" "$A" > "$A/curve.tsv" 2> "$RUN/logs/curve.log"; cat "$A/curve.tsv"
if grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null; then
  echo "arm $ARM complete ($EPOCHS_PLAN epochs)" | tee -a "$RUN/stages.txt"; touch "$A/DONE"
  rm -rf "$A/train/state.old"
  # activation density of the final model (inference cost of the sparse down projection), 16 micro-batches
  if [ ! -s "$A/final_density.npz.json" ]; then
    hp_cfg "$HP_T3/chain/00_start_arch.json" "$RUN/density.json" 'c["init"]="'"$A"'/train/model.tch"; c["out"]="'"$A"'/final_density.npz"; c["n_micro"]=16; c["act_scales"]="'"$STATE"'/strict.tch"; c["overrides"]["d_mlp"]='"$D_MLP"
    hp_stage density 20m bash "$HPG/trun.sh" 1 "$HPG/growth/fisher_units.py" "$RUN/density.json"
  fi
else
  echo "arm $ARM not complete: start the slot again to continue" | tee -a "$RUN/stages.txt"
fi
cat "$RUN/stages.txt"
