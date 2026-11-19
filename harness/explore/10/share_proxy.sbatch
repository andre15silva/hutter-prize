#!/bin/bash
# Slot 10 CPU proxy arm.  sbatch -A $HP_ACCOUNT --export=ALL,ARM=A,EXTRA="" share_proxy.sbatch
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 06:00:00
#SBATCH -J s10-share
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
OUT=$HP_WORK/runs/10-computable/${OUTSUB:-share}
mkdir -p $OUT
export OMP_NUM_THREADS=4
cd /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/10/harness/explore/10
$HP_WORK/venvs/train-env/.venv/bin/python -I share_proxy.py --arm "$ARM" --data "$HP_ENWIK9" $EXTRA \
  --out "$OUT/${TAG:-$ARM}_${SLURM_JOB_ID}.json"
