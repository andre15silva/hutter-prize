#!/bin/bash
# Slot 38: eval0 ablation map (one GPU job, run through the bound launcher of bind38.sh; HPG / L38 = snapshots).
# Every evaluation on the k40 rung package (every 40th document of the full package, 12.46 M scored tokens; it is
# in-sample for the full model and for all three rung parents, because the rungs nest).
#   TASKS (env, space separated, run in order; each task is sharded over the GPUs of the allocation):
#     map:<model>:<stride>       specs38 map (with heads)          model = parent2 | p2l2x20 | k10 | k20 | k40
#     maplite:<model>:<stride>   specs38 map --no-heads
#     combos:<model>:<stride>    specs38 combos from the model's map (pre-registered phase-2 joint removals)
# Output: $HP_WORK/runs/38-prune/eval0/<model>[-combos].jsonl (+ per-shard files, logs).
set -uo pipefail
HPG="${HPG:?run through the bound launcher}"; L38="${L38:?}"
source "$HPG/train_env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
R="$HP_WORK/runs/38-prune/eval0"; RUN="$HP_WORK/runs/38-prune/jobs/$JOB"; mkdir -p "$R" "$RUN/logs"
date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv
echo "job $JOB tasks [$TASKS]" | tee -a "$RUN/stages.txt"
LOCAL="/scratch/local/hp-38-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-38-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
t0=$(date +%s)
STAGE_STREAMS=8 bash "$HPG/stage_pkg.sh" "$HP_WORK/pkg/s33-k40" "$LOCAL/k40" copy > "$RUN/logs/stage.log" 2>&1 \
  || { echo "staging failed" | tee -a "$RUN/stages.txt"; tail "$RUN/logs/stage.log"; exit 5; }
echo "STAGE k40 wall_s=$(( $(date +%s) - t0 ))" | tee -a "$RUN/stages.txt"
hp_train_env "$LOCAL/k40"
export TF2_AR_CKPT=0
NGPU="$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 30 > "$RUN/logs/gpu.csv" 2>/dev/null & SMI=$!
U="$HP_WORK/runs/38-prune/units38.json"

run_task() {   # run_task <name> <cfg> <specs> <stride>
  local name=$1 cfg=$2 specs=$3 stride=$4 g pids=()
  echo "TASK $name specs $(grep -c . "$specs") stride $stride start $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
  for g in $(seq 0 $(( NGPU - 1 ))); do
    ( cd "$HP_T3/tree" && CUDA_VISIBLE_DEVICES=$g timeout 3h "$HP_PY" -m torch.distributed.run --nproc_per_node 1 \
        --master_port $(( 20000 + JOB % 1000 * 32 + g )) "$L38/ablate38.py" "$cfg" "$specs" "$R/$name.s$g.jsonl" \
        --shard $g --nshard $NGPU --stride $stride --tag "$name" ) > "$RUN/logs/$name.s$g.log" 2>&1 &
    pids+=($!)
  done
  wait "${pids[@]}"
  cat "$R/$name".s*.jsonl > "$R/$name.jsonl"
  echo "TASK $name done $(date -u +%FT%TZ): $(grep -c . "$R/$name.jsonl") lines" | tee -a "$RUN/stages.txt"
  grep -h '"spec": "orig"\|"spec": "base"' "$R/$name.jsonl" | cut -c1-200 | tee -a "$RUN/stages.txt"
}

cfg_of() {   # cfg_of <model> -> path
  local m=$1 c="$R/cfg-$1.json"
  case $m in
    parent2|p2l2x20) "$HP_PY" "$L38/mkcfg38.py" "$m" "$c" > /dev/null ;;
    k10|k20|k40) "$HP_PY" "$L38/mkcfg38.py" rung "$m" "$c" > /dev/null ;;
  esac
  echo "$c"
}

for t in $TASKS; do
  IFS=: read -r kind m st <<< "$t"
  c=$(cfg_of "$m") || { echo "cfg $m failed" | tee -a "$RUN/stages.txt"; continue; }
  case $kind in
    map) "$HP_PY" "$L38/specs38.py" map "$R/specs-$m.txt"; run_task "$m" "$c" "$R/specs-$m.txt" "${st:-1}" ;;
    maplite) "$HP_PY" "$L38/specs38.py" map "$R/specs-$m.txt" --no-heads; run_task "$m" "$c" "$R/specs-$m.txt" "${st:-1}" ;;
    combos)
      "$HP_PY" "$L38/specs38.py" combos "$R/$m.jsonl" "$U" "$R/specs-$m-combos.txt" | tee -a "$RUN/stages.txt"
      run_task "$m-combos" "$c" "$R/specs-$m-combos.txt" "${st:-1}" ;;
    *) echo "unknown task $t" | tee -a "$RUN/stages.txt" ;;
  esac
done
kill "$SMI" 2>/dev/null
echo "job $JOB finished $(date -u +%FT%TZ)" | tee -a "$RUN/stages.txt"
