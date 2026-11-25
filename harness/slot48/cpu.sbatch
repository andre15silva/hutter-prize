#!/bin/bash
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/48-wcode/logs/%x-%j.out
# Slot 48: run one analysis command on a CPU node.  sbatch -A $HP_ACCOUNT -J <name> [-c N -t T] cpu.sbatch <command...>
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
export PY=$HP_WORK/venvs/train-env/.venv/bin/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd $HP_WORK/runs/48-wcode
date -u +%FT%TZ; hostname
/usr/bin/time -v "$@"
date -u +%FT%TZ
