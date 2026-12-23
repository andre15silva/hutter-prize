#!/bin/bash
#SBATCH -J hp-102-twins
#SBATCH -p berzelius-cpu
#SBATCH -n 1 -c 2 --mem=15G
#SBATCH -t 01:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/102/%x-%j.out
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
PY=$HP_WORK/venvs/train-env/.venv/bin/python
OUT=$HP_WORK/runs/102/$SLURM_JOB_ID; mkdir -p $OUT
$PY -I $HP_WORK/wt/102/harness/explore102/twins.py $HP_ENWIK9 $HP_WORK/runs/45-headroom/stream_full.bin \
  $HP_WORK/upstream/cmix-neif-2.0/doc/stream_rate.tsv $OUT $HP_WORK/runs/e09/order_leader.txt
