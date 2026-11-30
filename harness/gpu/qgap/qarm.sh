#!/bin/bash
# Slot 04: ONE arm of the matched QAT experiment (upstream's rx7r.py QAT phase with the C1 size term), resumable.
# Bound with  bash harness/gpu/qgap/bind04.sh <slot> qgap/qarm.sh <env file>; starting the same slot again continues.
#
# Every arm = upstream's chain/06_qat.json (lr 5e-4, cosine_exact 1 -> 0.025 over the arm's updates, fakequant,
# scale init 256 batches, C1 rate term tau 0.25 with upstream's export rules, init_opt = the parent's moments),
# changed only in: name/out, init (the arm's start state), mixed (uniform grid file), epochs, eval/keep epochs, and
# the arm's own variable (lambda | grid). Upstream's 04_fisher allocation is replaced by a uniform grid (upstream's
# allocation gave qmax 7 to 99.75 % of rows, 1 to dead rows). Upstream's 07_fp32 stage (16 epochs at lr 1e-7) is
# replaced by the strict fp32 evaluation it effectively was.
#
# Variables (env file):
#   ARM, TAG        directory $HP_WORK/runs/04-qgap/$TAG/arms/$ARM
#   PKGROOT         package root
#   PARENT          bf16-phase start state (model.tch); PARENT_OPT its optimizer moments (opt.pt of an rx7q state)
#   QMAX            per-row grid of every weight quantizer (7 = upstream)
#   MIXED_SPEC      (slot 46) per-tensor precision map: space-separated <regex>=<qmax> rules over the quantizer names
#                   (qarm_util.py mixed-map); every other quantizer gets QMAX. The arm then trains, evaluates and
#                   exports with $A/init/mixed_map.npz instead of mixed_q$QMAX.npz.
#   MUON_WD         (slot 46) Muon weight decay of the QAT phase (rx7r hard-codes 0.1): writes c["hp_muon_wd"] and runs
#                   the trainer through qgap/rx7r_wd.py, which forces it at every optimizer step. Unset = rx7r.py as before.
#   PQN73_MODE      (slot 80) qn | pqn: slot 73's Quant-Noise / PQN early-QAT wrapper (rx7r_pqn.py), with PQN73_P0 (0),
#                   PQN73_F1 (0.6), PQN73_AMP (1.0); written to c["hp_pqn73"]. With PQN73_MODE set, the trainer is
#                   qgap/rx7r_b80.py, which applies hp_pqn73 and hp_muon_wd (if present) from cfg.json.
#   QMAX_START      grid that sets the initial weight scales (default QMAX). QMAX 15 + QMAX_START 7 = the control's
#                   start (step max|row|/7) with a wider clamp: the H1 arm.
#   LAMBDA          C1 price (upstream 2.7e-9 mean nats per weight bit); 0 = no size term
#   INIT_SCALES_FROM  optional quantised state (.tch) whose nonzero quantizer scales replace the init's (shipped start)
#   RATE_MODULE     rate_term.module (default upstream c1_rate_v2; c1_rate_v2s = size gradient on the scales too),
#   SCALE_GRAD      rate_term.scale_grad (True/False, c1_rate_v2s only)
#   WATCH_REF       reference arm dir for the watcher (written to $A/watch/ref); WATCH_SIDECAR (1) starts
#                   harness/gpu/watch/watch.py sidecar next to the trainer (WATCH_MODE alarm|enforce, default alarm)
#   EPOCHS          plan length; SCALE_STEPS (default 256: upstream); STRICT (1: strict fp32 eval of the final model)
#   NGPU, STOP_MARGIN (s before the allocation end at which rx7r is asked to stop at the next epoch end)
set -x
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
: "${ARM:?}" "${TAG:?}" "${PKGROOT:?}" "${PARENT:?}" "${PARENT_OPT:?}" "${QMAX:?}" "${LAMBDA:?}" "${EPOCHS:?}"
QMAX_START="${QMAX_START:-$QMAX}"; SCALE_STEPS="${SCALE_STEPS:-256}"
STATE="$HP_TRAIN/state/neif2-shipped"
A="$HP_WORK/runs/04-qgap/$TAG/arms/$ARM"; RUN="$A/jobs/$JOB"
if [ -n "${PQN73_MODE:-}" ]; then TRAINER="$HPG/qgap/rx7r_b80.py"
elif [ -n "${MUON_WD:-}" ]; then TRAINER="$HPG/qgap/rx7r_wd.py"; else TRAINER=rx7r.py; fi
TPAT="$(basename "$TRAINER")"
if [ -n "${MIXED_SPEC:-}" ]; then MIXED="$A/init/mixed_map.npz"; else MIXED="$A/init/mixed_q$QMAX.npz"; fi
source "$HPG/qgap/lib.sh"
mkdir -p "$RUN/logs" "$A/init"
T_END="$(hp_t_end)"; STOP_MARGIN="${STOP_MARGIN:-2400}"
date -u +%FT%TZ; hostname; nvidia-smi; cat "$HPG/../VERSION" 2>/dev/null
echo "arm $ARM qmax $QMAX (start $QMAX_START) lambda $LAMBDA epochs $EPOCHS pkg $PKGROOT parent $PARENT; allocation ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
LOCAL="/scratch/local/hp-04-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-04-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
[ -e "$PKGROOT/DONE" ] || { echo "package $PKGROOT has no DONE file" | tee -a "$RUN/stages.txt"; exit 5; }
[ -s "$PARENT" ] && [ -s "$PARENT_OPT" ] || { echo "parent $PARENT / $PARENT_OPT missing" | tee -a "$RUN/stages.txt"; exit 6; }
STAGE_STREAMS=12 hp_stage stage 120m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy \
  || hp_stage stage-link 5m bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" link || exit 5
U="$HP_PY $HPG/qgap/qarm_util.py"
# watcher (docs/protocol.md section 7): reference arm, owner job id (append: one id per job of this arm)
mkdir -p "$A/watch"
[ -n "${WATCH_REF:-}" ] && echo "$WATCH_REF" > "$A/watch/ref"
[ -n "${SLURM_JOB_ID:-}" ] && echo "$SLURM_JOB_ID" >> "$A/watch/owner"
export PYTHONPATH="$HPG/qgap/rate${PYTHONPATH:+:$PYTHONPATH}"   # slot-04 rate modules (rate_term.module), e.g. c1_rate_v2s

# ---------------- inputs (once): lifted start state, grid files, run configuration (= the resume signature)
if [ ! -s "$A/cfg.json" ]; then
  "$HP_PY" -I "$HP_T3/mlp_lift.py" "$PARENT" "$A/init/start.tch" | tee "$A/init/lift.log" || exit 6
  sha256sum "$PARENT" "$PARENT_OPT" > "$A/init/parent.sha256"
  for q in $QMAX $QMAX_START; do $U mixed "$STATE/qrow.npz" "$q" "$A/init/mixed_q$q.npz" || exit 6; done
  if [ -n "${MIXED_SPEC:-}" ]; then
    $U mixed-map "$STATE/qrow.npz" "$QMAX" "$A/init/mixed_map.npz" $MIXED_SPEC | tee "$A/init/mixed_map.log" || exit 6
  fi
  E='c["name"]="q04_'"$ARM"'"; c["out"]="'"$A"'/train"; c["init"]="'"$A"'/init/start.tch"; c["mixed"]="'"$MIXED"'"; '
  E="$E"'c["init_opt"]="'"$PARENT_OPT"'"; c["epochs"]='"$EPOCHS"'; c["eval_epochs"]=[]; c["keep_every"]=1; c["keep_epochs"]=['"$EPOCHS"']; '
  E="$E"'c["scale_steps"]='"$SCALE_STEPS"'; c["rate_term"]["lambda"]='"$LAMBDA"'; c.pop("init_only", None); '
  [ -n "${RATE_MODULE:-}" ] && E="$E"'c["rate_term"]["module"]="'"$RATE_MODULE"'"; '
  [ -n "${SCALE_GRAD:-}" ] && E="$E"'c["rate_term"]["scale_grad"]='"$SCALE_GRAD"'; '
  [ -n "${MUON_WD:-}" ] && E="$E"'c["hp_muon_wd"]='"$MUON_WD"'; '
  [ -n "${PQN73_MODE:-}" ] && E="$E"'c["hp_pqn73"]={"mode": "'"$PQN73_MODE"'", "p0": '"${PQN73_P0:-0}"', "f1": '"${PQN73_F1:-0.6}"', "amp": '"${PQN73_AMP:-1.0}"'}; '
  hp_cfg "$HP_T3/chain/06_qat.json" "$A/cfg.tmp" "$E" && mv "$A/cfg.tmp" "$A/cfg.json" || exit 6
  cp "$HP_T3/chain/06_qat.json" "$A/template.json"
fi
cp "$A/cfg.json" "$RUN/cfg.json"

# ---------------- QAT start state (once): rx7r init_only = scale init + fakequant + C1 setup, saved at step 0
if [ ! -s "$A/init/state0/state.json" ]; then
  rm -rf "$A/train" "$A/init/donor"
  hp_cfg "$A/cfg.json" "$RUN/init.json" 'c["init_only"]=True'
  hp_stage init 60m bash "$HPG/trun.sh" "$NGPU" "$TRAINER" "$RUN/init.json" || exit 6
  if [ "$QMAX_START" != "$QMAX" ]; then
    # the control's start scales: the same init on the QMAX_START grid, then its scales replace the arm's
    hp_cfg "$A/cfg.json" "$RUN/donor.json" 'c["init_only"]=True; c["out"]="'"$A"'/init/donor"; c["mixed"]="'"$A"'/init/mixed_q'"$QMAX_START"'.npz"'
    hp_stage init-donor 60m bash "$HPG/trun.sh" "$NGPU" "$TRAINER" "$RUN/donor.json" || exit 6
    $U graft-scales "$A/train/state" "$A/init/donor/state" "$A/init/graft.json" 2>&1 | tee "$RUN/logs/graft.log"
    [ -s "$A/init/graft.json" ] || { echo "graft failed" | tee -a "$RUN/stages.txt"; exit 6; }
  fi
  if [ -n "${INIT_SCALES_FROM:-}" ]; then
    # start from a quantised state's own scales (e.g. the shipped strict.tch: learned weight and activation scales)
    $U graft-scales "$A/train/state" "$INIT_SCALES_FROM" "$A/init/graft_from.json" 2>&1 | tee "$RUN/logs/graft_from.log"
    [ -s "$A/init/graft_from.json" ] || { echo "graft from $INIT_SCALES_FROM failed" | tee -a "$RUN/stages.txt"; exit 6; }
  fi
  rm -rf "$A/init/state0.tmp"; cp -r "$A/train/state" "$A/init/state0.tmp" && mv "$A/init/state0.tmp" "$A/init/state0"
  grep -h "PROBE\|INIT_ONLY\|scale init\|rate_term\|mixed precision\|lift" "$RUN/logs/init.log" | tail -n 12
fi

# ---------------- train (rx7r resumes from $A/train/state)
rm -f "$A/train/STOP"
( S=$(( $(hp_left) - STOP_MARGIN )); [ "$S" -gt 0 ] && sleep "$S"; mkdir -p "$A/train"; touch "$A/train/STOP" ) & WD=$!
for attempt in 1 2 3; do
  grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null && break
  [ "$(hp_left)" -gt $(( STOP_MARGIN / 2 + 600 )) ] || break
  SG=""
  if [ "$NGPU" -gt 1 ]; then
    # stall guard (train-a lost a job to an idle rank 0): if some GPU reads 0 % while another reads >= 50 % for
    # IDLE_MIN minutes, kill this arm's trainer; the loop resumes from the last saved epoch
    ( n=0; csv="$RUN/logs/train-$attempt.gpu.csv"; sleep 600
      while sleep 10; do
        if tail -n "$NGPU" "$csv" 2>/dev/null | awk -F', *' '$3==0{i++} $3>=50{b++} END{exit !(i>0 && b>0)}'; then n=$((n+1)); else n=0; fi
        if [ "$n" -ge $(( ${IDLE_MIN:-12} * 6 )) ]; then
          echo "STALL GUARD: lopsided GPU use for ${IDLE_MIN:-12} min, killing train-$attempt $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
          pkill -USR1 -f "$TPAT $A/cfg.json"; sleep 30; pkill -KILL -f "$TPAT $A/cfg.json"; n=0
        fi
      done ) & SG=$!
  fi
  WS=""
  if [ "${WATCH_SIDECAR:-1}" = 1 ] && [ -s "$HPG/watch/watch.py" ]; then
    ( cd "$A" && WATCH_OCC_PY="$HP_PY" "$HP_PY" "$HPG/watch/watch.py" sidecar "$A" ${WATCH_REF:+--ref "$WATCH_REF"} \
        --interval 60 --mode "${WATCH_MODE:-alarm}" > "$RUN/logs/watch-$attempt.log" 2>&1 ) & WS=$!
  fi
  hp_stage "train-$attempt" "$(( $(hp_left) - 600 ))s" bash "$HPG/trun.sh" "$NGPU" "$TRAINER" "$A/cfg.json"
  [ -n "$SG" ] && kill "$SG" 2>/dev/null
  [ -n "$WS" ] && kill "$WS" 2>/dev/null
  grep -h "^EPOCH\|^EVAL\|^STOP\|^RESUMED\|PROBE\|rank check\|Error\|error" "$RUN/logs/train-$attempt.log" | tail -n 30
  [ -e "$A/train/STOP" ] && break
done
kill "$WD" 2>/dev/null

# ---------------- strict deployed-form evaluation of the final model (fp32, int weights on the arm's grid, int8 acts)
if grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null; then
  echo "arm $ARM training complete ($EPOCHS epochs)" | tee -a "$RUN/stages.txt"
  if [ "${STRICT:-1}" = 1 ] && [ ! -s "$A/strict/result.json" ]; then
    rm -rf "$A/strict.tmp"; mkdir -p "$A/strict.tmp"
    hp_cfg "$HP_T3/chain/00_start_arch.json" "$A/strict.tmp/cfg.json" 'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["name"]="q04_'"$ARM"'_strict"; c["out"]="'"$A"'/strict.tmp"; c["phase"]="fp32"; c["init"]="'"$A"'/train/model.tch"; c["init_kind"]="quant"; c["mixed"]="'"$MIXED"'"'
    hp_stage strict 120m bash "$HPG/trun.sh" "$NGPU" "$HPG/qgap/qeval.py" "$A/strict.tmp/cfg.json" && [ -s "$A/strict.tmp/result.json" ] \
      && rm -rf "$A/strict" && mv "$A/strict.tmp" "$A/strict"
  fi
  [ -s "$A/strict/result.json" ] && touch "$A/DONE"
else
  echo "arm $ARM not complete: start the slot again to continue" | tee -a "$RUN/stages.txt"
fi
"$HP_PY" "$HPG/qgap/qarm_report.py" "$A" > "$A/report.json" 2> "$RUN/logs/report.log"; cat "$A/report.json"
cat "$RUN/stages.txt"
