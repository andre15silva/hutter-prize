#!/bin/bash
#SBATCH -J hp31-ana
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/logs/ana-%j.out
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
export OMP_NUM_THREADS=4
R=$HP_RUNS/s31/${RUN:?}
$HP_WORK/venvs/train-env/.venv/bin/python $HP_WORK/wt/31/harness/explore31/ana31.py --cost $HP_RUNS/s31/p2l2x20/cost.npz \
  --qfile $R/mid_0.pt --mid "$R/mid_*.pt" "$@" --out $R/report${TAG:-}.json
