#!/bin/bash
#SBATCH -p berzelius-cpu
#SBATCH -c 4
#SBATCH --mem=30G
#SBATCH -t 01:00:00
#SBATCH -J s22-sep
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/22/sep_%j.out
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
cd $HP_WORK/wt/22/harness/explore22
$HP_WORK/venvs/train-env/.venv/bin/python -I sepcount.py $HP_WORK/pkg/neif2-full/pkg/ppmd-bytes.uint8 $HP_RUNS/09-dump10/09-dump/l1_dump.bin 13023920 $HP_WORK/pkg/neif2-full/pkg/vocab-bitmap.u8
