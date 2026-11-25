#!/bin/bash
#SBATCH -J hp-gpu-47-fw
#SBATCH --gpus=1
#SBATCH -C thin
#SBATCH -t 04:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/47-fw-head/logs/%x-%j.out
# Slot 47, idea 1: fine-tune p2l2x20 (epoch-20 state, rx7r resume) by P in-order passes over a contiguous article slice,
# arm A (control, beta 0) and arm B (CE + beta * CE of the mixture with the coder's FW head, trained through the head's
# chunked recursion: harness/fwhead/rx7r_fw.py). 1 GPU (single_rank), lr multiplier LRM constant, size term as p2l2x20.
#   sbatch -A $HP_ACCOUNT --export=ALL,ARMS="fwA:0 fwB:1",P=8,LRM=0.1[,SMOKE=2] fwtrain.sbatch
# ARMS entries name:beta[:detach] (detach 1 = arm C, head stop-gradiented). SMOKE=N: stop after N optimizer steps (no state save), arms go to <name>-smoke.
set -x
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
JOB="${SLURM_JOB_ID:-manual$$}"
ARMS="${ARMS:-fwA:0 fwB:1}"; P="${P:-8}"; LRM="${LRM:-0.1}"; SMOKE="${SMOKE:-}"
D0="${D0:-3847}"; D1="${D1:-9142}"; CHUNK="${CHUNK:-512}"; MIXA="${MIXA:-0.6}"
PARENT=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/04-qgap/full/arms/p2l2x20
PKGROOT=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/neif2-full
B="$HP_WORK/runs/47-fw-head/gpu"
SNAP="$B/snap/$JOB"; mkdir -p "$SNAP"
cp -r "$HP_WORK/wt/40/harness/gpu" "$SNAP/gpu"; cp "$HP_WORK/wt/40/harness/env.sh" "$SNAP/"
cp -r "$HP_WORK/wt/47/harness/fwhead" "$SNAP/fwhead"; rm -f "$SNAP/fwhead/fwrep"
( cd "$HP_WORK/wt/47" && git rev-parse HEAD && git status --short harness ) > "$SNAP/VERSION" 2>&1
HPG="$SNAP/gpu"
source "$HPG/train_env.sh"
RUN="$B/jobs/$JOB"; RUN0="$RUN"
source "$HPG/qgap/lib.sh"
mkdir -p "$RUN/logs"
date -u +%FT%TZ; hostname; nvidia-smi
LOCAL="/scratch/local/hp-47-$JOB"; mkdir -p "$LOCAL"
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
hp_stage stage-link 10m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
PE=20; TE=$(( PE + P ))
for spec in $ARMS; do
  IFS=: read -r NAME BETA DET <<< "$spec"; DET="${DET:-0}"
  [ -n "$SMOKE" ] && NAME="$NAME-smoke"
  A="$B/$NAME"; RUN="$A/jobs/$JOB"; mkdir -p "$A/watch" "$A/train" "$RUN/logs"
  touch "$A/watch/single_rank"; echo "$JOB" >> "$A/watch/owner"
  if [ -n "$SMOKE" ]; then rm -rf "$A/train"; mkdir -p "$A/train"; fi
  if [ ! -s "$A/train/state/state.json" ] && [ ! -s "$A/train/state.old/state.json" ]; then
    cp -r "$PARENT/train/state" "$A/train/state.copy" && mv "$A/train/state.copy" "$A/train/state"
    sha256sum "$PARENT/train/state/"* > "$A/parent_state.sha256"
  fi
  E='c["name"]="s47_'"$NAME"'"; c["out"]="'"$A"'/train"; c["epochs"]='"$(( TE + 1 ))"'; c.pop("cosine_exact", None); '
  E="$E"'c["anneal"]={"from_mult": '"$LRM"', "to_mult": '"$LRM"'}; '
  E="$E"'c["plan_transition"]=["epochs", "total_batches", "cosine_exact", "anneal", "world", "accum"]; c["stop_at"]='"$TE"'; '
  E="$E"'c["eval_epochs"]=[]; c["keep_epochs"]=[]; c["keep_every"]=1; c["state_every"]=1; '
  E="$E"'c["_fw"]={"slice": ['"$D0"', '"$D1"'], "from_epoch": '"$PE"', "beta": '"$BETA"', "mix_a": '"$MIXA"', "chunk": '"$CHUNK"', "kf": 1.5e-3, "detach": '"$DET"'}; '
  [ -n "$SMOKE" ] && E="$E"'c["stop_step"]=10892+'"$SMOKE"'; '
  hp_cfg "$PARENT/cfg.json" "$A/cfg.json" "$E" || exit 6
  cp "$A/cfg.json" "$RUN/cfg-$NAME.json"
  WS=""
  ( cd "$A" && WATCH_OCC_PY="$HP_PY" "$HP_PY" "$HP_REPO/harness/gpu/watch/watch.py" sidecar "$A" --interval 60 --mode alarm \
      > "$RUN/logs/watch-$NAME.log" 2>&1 ) & WS=$!
  hp_stage "train-$NAME" 200m bash "$HPG/trun.sh" 1 "$SNAP/fwhead/rx7r_fw.py" "$A/cfg.json"
  kill "$WS" 2>/dev/null
  grep -h "^EPOCH\|RESUMED\|PLAN TRANSITION\|FW47\|STOP\|Error\|error\|Traceback" "$RUN/logs/train-$NAME.log" | tail -n 30
  tail -n 3 "$A/train/fw.r0.jsonl" 2>/dev/null
done
cat "$RUN0/stages.txt" 2>/dev/null
nvidia-smi --query-gpu=memory.used --format=csv
