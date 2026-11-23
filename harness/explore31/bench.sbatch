#!/bin/bash
#SBATCH -J hp31-bench
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 00:20:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/bench-%j.out
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
hp_train_env $HP_RUNS/s31/pkg
export OMP_NUM_THREADS=8
cd $HP_T3/tree
$HP_PY $HP_WORK/wt/31/harness/explore31/bench31.py 2>&1 | grep -v Warn
