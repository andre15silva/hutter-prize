#!/bin/bash
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/45-headroom/logs/%x-%j.out
# Slot 45: run one analysis command on a CPU node.  sbatch -J <name> cpu.sbatch <command...>
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
export PY=$HP_WORK/venvs/train-env/.venv/bin/python
cd $HP_WORK/runs/45-headroom
date -u +%FT%TZ; hostname
/usr/bin/time -v "$@"
date -u +%FT%TZ
