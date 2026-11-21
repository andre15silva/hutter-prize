#!/bin/bash
# Slot 25 CPU proxy arm:  sbatch -A $HP_ACCOUNT --export=ALL,TAG=<name>,ARGS="--mode ft ..." loop_proxy.sbatch
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 10:00:00
#SBATCH -J s25-proxy
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/25-loop/proxy/logs/%x-%j.out
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
OUT=$HP_WORK/runs/25-loop/proxy
mkdir -p $OUT/logs
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/25/harness/slot25/proxy
git -C . rev-parse HEAD 2>/dev/null || true
echo "tag=$TAG args=$ARGS node=$(hostname) start=$(date -u +%FT%TZ)"
$HP_WORK/venvs/train-env/.venv/bin/python -I loop_proxy.py --data "$HP_ENWIK9" $ARGS --out "$OUT/${TAG}_${SLURM_JOB_ID}.json"
echo "end=$(date -u +%FT%TZ)"
