#!/bin/bash
#SBATCH -J hp31-gprof
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 00:40:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/gprof16-%j.out
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
hp_train_env $HP_RUNS/s31/pkg
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 G31_PROFILE=0
S=$HP_RUNS/s31/p2l2x20/state
cd $HP_T3/tree
$HP_PY $HP_WORK/wt/31/harness/explore31/grad31.py --state $S/strict.tch --qrow $S/qrow.npz --cfg $S/arch.json \
  --mode mid --threads 8 --tokens-per-shard 30000 --maxlen 16384 --out $HP_RUNS/s31/test/prof16.pt 2>&1 | grep --line-buffered -v Warning
