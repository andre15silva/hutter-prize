#!/bin/bash
# Slot 40 arm (b), POST HOC (added after the flip count, not pre-registered): continue p2l2x20 by EPOCHS_MORE epochs
# at its final lr (constant multiplier 0.025: anneal 0.025 -> 0.025; size term on, lambda 5.4e-9 as p2l2x20; Muon/AdamW
# moments and C1 state carried by rx7r's own resume from a copy of p2l2x20's train/state), in two arms:
#   ctl<E>  plain continuation (control: extra epochs at final lr alone)
#   frz<E>  same, with the oscillating codes (freeze_spec.py, >= 2 flips over e15-e20) fixed to their majority value
# The plan has EPOCHS_MORE+1 extra epochs and stops (stop_at) after EPOCHS_MORE, so rx7r saves the state and exits
# without its QAT-phase final eval; then a strict deployed eval (qeval.py) of each. Resumable (rx7r resume; a finished arm is skipped).
# Env: PARENT_ARM, PKGROOT, FREEZE_NPZ, EPOCHS_MORE (1), ARMS ("ctl frz"), NGPU (must equal the parent's world, 2)
#   FRZ_MUON_WD (optional, slot 80: Muon wd of the continuation, default rx7r's 0.1), SKIP_STRICT (1: no strict eval)
#   ARMS entries "kind" (arm = kind$EM from PARENT_ARM) or "name:kind:seed:parent_dir[:freeze_npz]" (seed -1 = upstream order;
#   parent_dir holds cfg.json and train/state; its state epoch is the resume point).
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${PARENT_ARM:?}" "${PKGROOT:?}" "${FREEZE_NPZ:?}"
EM="${EPOCHS_MORE:-1}"; ARMS="${ARMS:-ctl frz}"
# slot 80: own run tree (slot 40: runs/40-fp32/frz)
B="$HP_WORK/runs/${FIN_RUNS:-80-bundle}/frz"; RUN="$B/jobs/$JOB"; RUN0="$RUN"
source "$HPG/qgap/lib.sh"
mkdir -p "$RUN/logs"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"
LOCAL="/scratch/local/hp-40-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-40-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
for spec in $ARMS; do
  IFS=: read -r f1 f2 f3 f4 f5 <<< "$spec"; FZ="${f5:-$FREEZE_NPZ}"
  if [ -n "$f2" ]; then ARM="$f1"; kind="$f2"; SEED="$f3"; PAR="$f4"; else kind="$f1"; ARM="$kind$EM"; SEED=-1; PAR="$PARENT_ARM"; fi
  PE=$("$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["epoch"])' "$PAR/train/state/state.json")
  TE=$(( PE + EM ))
  A="$B/$ARM"; RUN="$A/jobs/$JOB"; mkdir -p "$A/watch" "$A/train" "$RUN/logs"
  [ -s "$A/strict/result.json" ] && { echo "skip $ARM (done)" | tee -a "$RUN/stages.txt"; continue; }
  [ -n "${SLURM_JOB_ID:-}" ] && echo "$SLURM_JOB_ID" >> "$A/watch/owner"
  if [ ! -s "$A/train/state/state.json" ] && [ ! -s "$A/train/state.old/state.json" ]; then
    cp -r "$PAR/train/state" "$A/train/state.copy" && mv "$A/train/state.copy" "$A/train/state"
    sha256sum "$PAR/train/state/"* > "$A/parent_state.sha256"
  fi
  E='c["name"]="s40_'"$ARM"'"; c["out"]="'"$A"'/train"; c["epochs"]='"$(( TE + 1 ))"'; c.pop("cosine_exact", None); c["anneal"]={"from_mult": 0.025, "to_mult": 0.025}; '
  E="$E"'c["plan_transition"]=["epochs", "total_batches", "cosine_exact", "anneal"]; c["stop_at"]='"$TE"'; c["eval_epochs"]=[]; c["keep_epochs"]=[]; c["keep_every"]=1; '
  E="$E"'c.pop("freeze_npz", None); c.pop("data_seed", None); '
  E="$E"'c.pop("hp_muon_wd", None); c.pop("hp_pqn73", None); '   # slot 80: the finish runs rx7r_freeze.py = stk1's recipe (Muon wd 0.1, no Quant-Noise)
  [ -n "${FRZ_MUON_WD:-}" ] && E="$E"'c["hp_muon_wd"]='"$FRZ_MUON_WD"'; '   # slot 80 b80w finish: parent's Muon wd (0) instead of rx7r's 0.1
  [ "$kind" = frz ] && E="$E"'c["freeze_npz"]="'"$FZ"'"; '
  [ "$SEED" -ge 0 ] && E="$E"'c["data_seed"]={"from_epoch": '"$PE"', "seed": '"$SEED"'}; '
  hp_cfg "$PAR/cfg.json" "$A/cfg.json" "$E" || exit 6
  cp "$A/cfg.json" "$RUN/cfg-$ARM.json"
  WS=""
  if [ -s "$HP_REPO/harness/gpu/watch/watch.py" ]; then
    ( cd "$A" && WATCH_OCC_PY="$HP_PY" "$HP_PY" "$HP_REPO/harness/gpu/watch/watch.py" sidecar "$A" --interval 60 --mode alarm \
        > "$RUN/logs/watch-$ARM.log" 2>&1 ) & WS=$!
  fi
  hp_stage train-1 150m bash "$HPG/trun.sh" "$NGPU" "$HPG/fp32fin/rx7r_freeze.py" "$A/cfg.json"
  [ -n "$WS" ] && kill "$WS" 2>/dev/null
  grep -h "^EPOCH\|RESUMED\|PLAN TRANSITION\|FREEZE\|STOP\|rank check\|Error\|error" "$RUN/logs/train-1.log" | tail -n 20
  M="$A/train/state/model.tch"
  "$HP_PY" -c 'import json,sys; m=json.load(open(sys.argv[1])); sys.exit(0 if m["epoch"]==int(sys.argv[2]) else 1)' "$A/train/state/state.json" "$TE" \
    || { echo "$ARM did not reach epoch $TE" | tee -a "$RUN/stages.txt"; continue; }
  [ "${SKIP_STRICT:-0}" = 1 ] && { echo "$ARM reached epoch $TE; strict eval skipped (SKIP_STRICT=1)" | tee -a "$RUN0/stages.txt"; continue; }
  rm -rf "$A/strict.tmp"; mkdir -p "$A/strict.tmp"
  NPZ="$("$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["mixed"])' "$A/cfg.json")"
  hp_cfg "$HP_T3/chain/00_start_arch.json" "$A/strict.tmp/cfg.json" 'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["name"]="s40_'"$ARM"'_strict"; c["out"]="'"$A"'/strict.tmp"; c["phase"]="fp32"; c["init"]="'"$M"'"; c["init_kind"]="quant"; c["mixed"]="'"$NPZ"'"'
  hp_stage "strict-$ARM" 60m bash "$HPG/trun.sh" "$NGPU" "$HPG/qgap/qeval.py" "$A/strict.tmp/cfg.json" && [ -s "$A/strict.tmp/result.json" ] \
    && rm -rf "$A/strict" && mv "$A/strict.tmp" "$A/strict"
  [ -s "$A/strict/result.json" ] && "$HP_PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print("STRICT", sys.argv[2], r["evals"][-1]["bits_per_tok"], r["codes"]["code_MB_pooled"])' "$A/strict/result.json" "$ARM" | tee -a "$RUN0/stages.txt"
done
cat "$RUN0/stages.txt"
