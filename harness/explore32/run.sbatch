#!/bin/bash
#SBATCH -p berzelius-cpu
#SBATCH -A berzelius-2026-259
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s32/logs/%x-%j.out
# usage: sbatch -J <tag> run.sbatch <args for blk_proxy.py>
set -e
PY=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/venvs/train-env/.venv/bin/python
cd /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/32
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "job $SLURM_JOB_ID host $(hostname) args: $*"
$PY -I harness/explore32/blk_proxy.py --threads $SLURM_CPUS_PER_TASK "$@"
