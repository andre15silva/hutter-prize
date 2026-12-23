#!/bin/bash
#SBATCH -J hp-102-dcost
#SBATCH -p berzelius-cpu
#SBATCH -n 1 -c 1 --mem=7G
#SBATCH -t 00:20:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/102/%x-%j.out
# usage: sbatch --export=ALL,LINES=<twins job dir>/lines.tsv dump_cost.sbatch
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
$HP_WORK/venvs/train-env/.venv/bin/python -I $HP_WORK/wt/102/harness/explore102/dump_cost.py \
  $HP_RUNS/102-slice/09-ord/l1_dump.bin $HP_WORK/runs/45-headroom/stream_full.bin $HP_WORK/runs/102/slice/slice.env \
  $LINES $HP_WORK/upstream/cmix-neif-2.0/doc/stream_rate.tsv
