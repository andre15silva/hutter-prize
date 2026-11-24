#!/bin/bash
#SBATCH -J hp35-soft
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 00:45:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s35/logs/soft-%j.out
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
export OMP_NUM_THREADS=4
$HP_WORK/venvs/train-env/.venv/bin/python $HP_WORK/wt/35/harness/explore35/soft35.py $HP_RUNS/s31/r1 $HP_RUNS/s35/soft35.json
