# Slot 04 (copied from slot 05 growth/lib.sh): shared shell helpers of proof.sh and arm.sh. Source after harness/gpu/train_env.sh; needs $RUN.
# hp_stage <name> <timeout> <cmd...>   one logged stage: $RUN/logs/<name>.{log,rc,gpu.csv}, a line in $RUN/stages.txt
# hp_cfg <template.json> <out.json> <python statements on c>   (harness/gpu/mkcfg.py with an absolute template)
# hp_t_end / hp_left                   end of the Slurm allocation (epoch s) / seconds left
# hp_bits <result.json>                bits/token of the last evaluation in an rx3a/rx7q result.json
hp_stage() {
  local name=$1 tmo=$2 rc t0 smi; shift 2
  mkdir -p "$RUN/logs"
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 \
    > "$RUN/logs/$name.gpu.csv" 2>/dev/null & smi=$!
  t0=$(date +%s)
  timeout --signal=TERM --kill-after=120 "$tmo" "$@" > "$RUN/logs/$name.log" 2>&1; rc=$?
  kill "$smi" 2>/dev/null; wait "$smi" 2>/dev/null
  echo "$rc" > "$RUN/logs/$name.rc"
  echo "STAGE $name exit=$rc wall_s=$(( $(date +%s) - t0 )) $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
  tail -n 8 "$RUN/logs/$name.log"
  return $rc
}
hp_cfg() { "$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$1" "$2" "$3"; }
hp_t_end() {
  local E=""
  if [ -n "${HP_T_END:-}" ]; then echo "$HP_T_END"; return; fi
  if [ -n "${SLURM_JOB_ID:-}" ] && command -v squeue >/dev/null 2>&1; then
    E="$(squeue -h -j "$SLURM_JOB_ID" -o %e 2>/dev/null | head -1)"
    [ -n "$E" ] && E="$(date -d "$E" +%s 2>/dev/null || true)"
  fi
  [ -n "$E" ] && echo "$E" || echo $(( $(date +%s) + ${HP_SLOT_HOURS:-4} * 3600 ))
}
hp_left() { echo $(( ${T_END:?} - $(date +%s) )); }
hp_bits() { "$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["evals"][-1]["bits_per_tok"])' "$1" 2>/dev/null; }
