#!/bin/bash
# Slot 14 retrieval-input CPU proxy.  sbatch -A $HP_ACCOUNT --export=ALL,TAG=main,EXTRA="" retr_proxy.sbatch
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem=110G
#SBATCH -t 08:00:00
#SBATCH -J s14-retr
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
export OMP_NUM_THREADS=16
$HP_WORK/venvs/train-env/.venv/bin/python -I $HP_WORK/wt/14/exp14/retr_proxy.py \
  --data $HP_WORK/runs/03-anatomy/bed/censpruef_strom.bin --dir $HP_WORK/runs/14/rp-${TAG} ${EXTRA:-}
