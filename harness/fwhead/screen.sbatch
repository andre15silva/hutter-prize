#!/bin/bash
#SBATCH -J hp-47-screen
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/47-fw-head/logs/%x-%j.out
# Slot 47: fwrep arm screen on the A19/B150 capture records.  ARMS=<armfile.json> OUT=<dir>
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
: "${ARMS:?}" "${OUT:?}"
$HP_WORK/venvs/train-env/.venv/bin/python -I $HP_WORK/wt/47/harness/fwhead/screen.py "$ARMS" "$OUT" "$SLURM_CPUS_PER_TASK"
