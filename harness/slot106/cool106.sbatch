#!/bin/bash
#SBATCH -A berzelius-2026-371
#SBATCH -J hp106-cool
#SBATCH -C thin
#SBATCH --gpus=1
#SBATCH -t 00:50:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/106-gates/logs/%x-%j.out
# cool106.sbatch: J027 step 2, the four matched 2-epoch cooldowns (k10/k20 x wd0/ctl; ARMS_FILE selects a subset) concurrently on one A100 (at most 2 per 40 GB GPU: 4 OOMed in job 18826810),
# slot 44's trainer wrapper (rx7q_s44.py, snapshot of wt/44) and slot 44's batch sizes (131,072 tokens).
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
R=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/106-gates
SNAP=$R/snap/$SLURM_JOB_ID; mkdir -p "$SNAP"
cp -r /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/44/harness/slot33 /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/44/harness/slot44 "$SNAP/"
git -C /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/44 rev-parse HEAD > "$SNAP/VERSION"
LOCAL=/scratch/local/hp-106-$SLURM_JOB_ID; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL=/dev/shm/hp-106-$SLURM_JOB_ID; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv
hp_train_env "$LOCAL/k10"
export TFT_OPTIMIZER_BATCH_TOKENS=131072 TFT_MICRO_BATCH_TOKENS=131072
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
for p in k10 k20; do
  t0=$(date +%s)
  STAGE_STREAMS=8 bash /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/stage_pkg.sh "$HP_WORK/pkg/s33-$p" "$LOCAL/$p" copy > "$R/logs/stage-$p-$SLURM_JOB_ID.log" 2>&1 || { echo "staging $p failed"; exit 5; }
  echo "STAGE $p wall_s=$(( $(date +%s) - t0 ))"
done
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 30 > "$R/logs/gpu-$SLURM_JOB_ID.csv" 2>/dev/null & SMI=$!
port=29610; pids=()
while read -r d rung arm; do
  [ -n "$d" ] || continue
  mkdir -p "$d/logs"
  ( export PKG="$LOCAL/$rung" TFT_DATA_DIR="$LOCAL/$rung" PK_DUMP_DIR="$LOCAL/$rung" HP_PORT=$port CUDA_VISIBLE_DEVICES=0
    exec bash /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/trun.sh 1 "$SNAP/slot44/rx7q_s44.py" "$d/cfg.json" ) \
    > "$d/logs/train-$SLURM_JOB_ID.log" 2>&1 &
  pids+=($!); echo "started $rung $arm pid $! port $port"; port=$((port + 1))
done < "${ARMS_FILE:-$R/cool/arms.txt}"
rc=0
for p in "${pids[@]}"; do wait "$p" || { echo "arm pid $p failed"; rc=1; }; done
kill "$SMI" 2>/dev/null
date -u +%FT%TZ
while read -r d rung arm; do echo "== $rung $arm"; grep -h '^EVAL\|init_opt\|s44:' "$d/logs/train-$SLURM_JOB_ID.log"; done < "${ARMS_FILE:-$R/cool/arms.txt}"
exit $rc
