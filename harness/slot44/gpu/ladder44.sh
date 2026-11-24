#!/bin/bash
# Slot 44: one GPU job of the ladder screen (run through bind44.sh; HPG / L33 / L44 = snapshots).
# Env: MODE = smoke | main, ARMS = "sel vmr adm wd4 wd0 uk tk" (plan44.py names), PER_GPU (main default 1: one A100
# per arm), S44_SEL_IMPL (flex | dense), STOP_MARGIN.
#   smoke: stage k40; smoke44.py (selective attention flex vs dense: loss, grads, time, memory); then every arm for
#          40 optimizer steps on k40 (plan44.py smoke) through gpu/multi33.sh.
#   main : stage k10/k20/k40; plan44.py set (longest first); gpu/multi33.sh runs the arms (watcher sidecar on;
#          gate33.py --kind ft for fine-tune arms, --kind damaged + watch/own_gates for the tie arms).
set -uo pipefail
HPG="${HPG:?run through the bound launcher}"; L33="${L33:?}"; L44="${L44:?}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
export RUN="$HP_WORK/runs/44-ladder/jobs/$JOB"; mkdir -p "$RUN/logs"
hp_t_end() {
  local E=""
  if [ -n "${SLURM_JOB_ID:-}" ]; then E="$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null | head -1)"; [ -n "$E" ] && E="$(date -d "$E" +%s 2>/dev/null || true)"; fi
  [ -n "$E" ] && echo "$E" || echo $(( $(date +%s) + ${HP_SLOT_HOURS:-2} * 3600 ))
}
export T_END="$(hp_t_end)"
date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv; cat "$L44/../VERSION" 2>/dev/null
echo "job $JOB mode $MODE arms [$ARMS] ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
export LOCAL="/scratch/local/hp-44-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-44-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
hp_train_env "$LOCAL/pkg"
export TFT_OPTIMIZER_BATCH_TOKENS="${OPT_BATCH:-131072}" TFT_MICRO_BATCH_TOKENS="${MICRO_BATCH:-131072}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PK="k10 k20 k40"; [ "$MODE" = smoke ] && PK="k40"
for p in $PK; do
  t0=$(date +%s)
  STAGE_STREAMS=8 bash "$HPG/stage_pkg.sh" "$HP_WORK/pkg/s33-$p" "$LOCAL/$p" copy > "$RUN/logs/stage-$p.log" 2>&1 \
    || { echo "staging $p failed" | tee -a "$RUN/stages.txt"; tail "$RUN/logs/stage-$p.log"; exit 5; }
  echo "STAGE $p wall_s=$(( $(date +%s) - t0 ))" | tee -a "$RUN/stages.txt"
done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 15 > "$RUN/logs/gpu.csv" 2>/dev/null & SMI=$!
# shellcheck disable=SC2086
if [ "$MODE" = smoke ]; then
  SET=$("$HP_PY" "$L44/plan44.py" smoke "$RUN/set-smoke44.txt" "$L44/rx7q_s44.py" $ARMS) || { echo "plan44 failed" | tee -a "$RUN/stages.txt"; exit 6; }
  CFG=$(awk '$1 ~ /\/sel$/ {print $2}' "$SET" | head -1)
  if [ -n "$CFG" ]; then
    t0=$(date +%s)
    ( export PKG="$LOCAL/k40" TFT_DATA_DIR="$LOCAL/k40" PK_DUMP_DIR="$LOCAL/k40" CUDA_VISIBLE_DEVICES=0 \
        TRITON_CACHE_DIR="$LOCAL/cache/triton" TORCHINDUCTOR_CACHE_DIR="$LOCAL/cache/inductor"
      cd "$HP_T3/tree" && SMOKE_SKIP_PLAIN="${SMOKE_SKIP_PLAIN:-0}" timeout 40m "$HP_PY" "$L44/smoke44.py" "$CFG" "$RUN/smoke44.json" ) > "$RUN/logs/smoke44.log" 2>&1
    echo "SMOKE44 rc=$? wall_s=$(( $(date +%s) - t0 ))" | tee -a "$RUN/stages.txt"
    grep -h '^{' "$RUN/logs/smoke44.log" | tee -a "$RUN/stages.txt"
  fi
  SET="$SET" PER_GPU="${PER_GPU:-3}" bash "$L33/gpu/multi33.sh"
else
  SET=$("$HP_PY" "$L44/plan44.py" set "$RUN/set-ladder44.txt" "$L44/rx7q_s44.py" $ARMS) || { echo "plan44 failed" | tee -a "$RUN/stages.txt"; exit 6; }
  cat "$SET" >> "$RUN/stages.txt"
  SET="$SET" PER_GPU="${PER_GPU:-1}" bash "$L33/gpu/multi33.sh"
fi
kill "$SMI" 2>/dev/null
echo "job $JOB finished $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
cat "$RUN/stages.txt"
