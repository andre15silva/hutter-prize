#!/bin/bash
#SBATCH -A berzelius-2026-371
#SBATCH -J hp106-cpu
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:20:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/106-gates/logs/%x-%j.out
# cpu106.sbatch <script.py> [args...]: a small CPU job of slot 106 in the training venv
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
"$HP_PY" "$@"
