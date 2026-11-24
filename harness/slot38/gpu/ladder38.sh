#!/bin/bash
# Slot 38: ladder screen in prune mode (one GPU job, run through bind38.sh; HPG / L33 / L38 = snapshots).
# Env: ARMS = "name=spec name=spec ..." (prune38 spec syntax), PER_GPU (default 2), STOP_MARGIN.
# Same machinery as slot 33's ladder33.sh "ft" step: stage the three rung packages, then gpu/multi33.sh runs the arms
# (several per GPU), each with the watcher sidecar and gate33.py --kind damaged (writes <arm>/watch/own_gates).
set -uo pipefail
HPG="${HPG:?run through the bound launcher}"; L33="${L33:?}"; L38="${L38:?}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
export RUN="$HP_WORK/runs/38-prune/jobs/$JOB"; mkdir -p "$RUN/logs"
hp_t_end() {
  local E=""
  if [ -n "${SLURM_JOB_ID:-}" ]; then E="$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null | head -1)"; [ -n "$E" ] && E="$(date -d "$E" +%s 2>/dev/null || true)"; fi
  [ -n "$E" ] && echo "$E" || echo $(( $(date +%s) + ${HP_SLOT_HOURS:-2} * 3600 ))
}
export T_END="$(hp_t_end)"
date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv
echo "job $JOB arms [$ARMS] ends $(date -u -d "@$T_END" +%FT%TZ)" | tee -a "$RUN/stages.txt"
export LOCAL="/scratch/local/hp-38-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-38-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
hp_train_env "$LOCAL/pkg"
export TFT_OPTIMIZER_BATCH_TOKENS="${OPT_BATCH:-131072}" TFT_MICRO_BATCH_TOKENS="${MICRO_BATCH:-131072}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
for p in k10 k20 k40; do
  t0=$(date +%s)
  STAGE_STREAMS=8 bash "$HPG/stage_pkg.sh" "$HP_WORK/pkg/s33-$p" "$LOCAL/$p" copy > "$RUN/logs/stage-$p.log" 2>&1 \
    || { echo "staging $p failed" | tee -a "$RUN/stages.txt"; tail "$RUN/logs/stage-$p.log"; exit 5; }
  echo "STAGE $p wall_s=$(( $(date +%s) - t0 ))" | tee -a "$RUN/stages.txt"
done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 15 > "$RUN/logs/gpu.csv" 2>/dev/null & SMI=$!
# shellcheck disable=SC2086
SET=$("$HP_PY" "$L38/plan38.py" set "$RUN/set-ladder38.txt" "$L38/rx7q_prune38.py" $ARMS) || { echo "plan38 failed" | tee -a "$RUN/stages.txt"; exit 6; }
cat "$SET" >> "$RUN/stages.txt"
SET="$SET" PER_GPU="${PER_GPU:-2}" bash "$L33/gpu/multi33.sh"
kill "$SMI" 2>/dev/null
echo "job $JOB finished $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
cat "$RUN/stages.txt"
