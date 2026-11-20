#!/bin/bash
#SBATCH -J hp20-dry
#SBATCH -p berzelius-cpu
#SBATCH -c 4
#SBATCH -t 00:40:00
# Slot 20: CPU dry run of the window-1024 arm configuration (model build at window 1024, strict load of the
# shipped warm state, package loader on C40, first forward pass until the first GPU-only kernel).
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
HPG=/proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu
source $HPG/train_env.sh
W=/scratch/local/hp20dry-$SLURM_JOB_ID; mkdir -p $W; trap 'rm -rf $W' EXIT
bash $HPG/stage_pkg.sh $HP_WORK/pkg/neif2-c40 $W/pkg link || exit 1
hp_train_env $W/pkg
cd "$HP_T3/tree" && "$HP_PY" $HPG/cpu_dryrun.py $HP_WORK/wt/20/harness/slot20/gpu/dryrun_arm_win1024.json 2>&1 | tail -25
