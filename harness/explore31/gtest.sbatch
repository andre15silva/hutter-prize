#!/bin/bash
#SBATCH -J hp31-gtest
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 01:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/gtest-%j.out
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
hp_train_env $HP_RUNS/s31/pkg
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
S=$HP_RUNS/s31/p2l2x20/state
mkdir -p $HP_RUNS/s31/test
cd $HP_T3/tree
lscpu | grep "Model name"
/usr/bin/time -v $HP_PY $HP_WORK/wt/31/harness/explore31/grad31.py --state $S/strict.tch --qrow $S/qrow.npz --cfg $S/arch.json \
  --mode true --check --threads 8 --tokens-per-shard 40000 --maxlen 16384 --out $HP_RUNS/s31/test/true0.pt 2>&1 | grep -v Warning
