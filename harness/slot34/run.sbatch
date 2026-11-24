#!/bin/bash
#SBATCH -p berzelius-cpu
#SBATCH -A berzelius-2026-259
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/34-tok/logs/%x-%j.out
# usage: sbatch -J <tag> run.sbatch "<args for tok_proxy.py>" ["<args for a second run>" ...]  (runs sequentially)
set -e
PY=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/venvs/train-env/.venv/bin/python
cd /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/34
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "job $SLURM_JOB_ID host $(hostname) $(date -u)"
for args in "$@"; do
  echo "== $args"
  $PY -I harness/slot34/tok_proxy.py --threads $SLURM_CPUS_PER_TASK $args
done
echo "done $(date -u)"
