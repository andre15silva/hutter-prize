#!/bin/bash
#SBATCH -p berzelius-cpu
#SBATCH -c 2
#SBATCH --mem=15G
#SBATCH -t 00:30:00
#SBATCH -J s22-bands
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/22/bands_%j.out
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
cd $HP_WORK/wt/22/harness/explore22
$HP_WORK/venvs/train-env/.venv/bin/python -I code_bands.py $HP_RUNS/09-dump10/09-dump/l1_dump.bin 18930000 $HP_RUNS/22/cls_09dump.npy
