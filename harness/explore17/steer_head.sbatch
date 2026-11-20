#!/bin/bash
#SBATCH -J hp-17-steer
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=30G
#SBATCH -t 04:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/17-steer/%x-%j.out
# slot 17: oracle per-document head side information. args: SLICE (A19|B150) ROWS (0 = all) VARIANTS TAG
set -euo pipefail
W=/proj/assert-berzelius/users/x_andaf/hutter-prize-work
cd $W/runs/17-steer
$W/venvs/train-env/.venv/bin/python $W/wt/17/harness/explore17/steer_head.py \
  $W/runs/07-dyneval/p1/$SLICE/capture.capture.npz $W/train/state/neif2-shipped/strict.tch \
  $W/runs/17-steer/head-$SLICE-$TAG.json --rows $ROWS --variants $VARIANTS
