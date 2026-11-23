#!/bin/bash
#SBATCH -J hp31-prep
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 01:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/prep-%j.out
# Slot 31 step 1: per-weight coder cost of the p2l2x20 container, and container -> strict.tch (integer-checked)
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
C=$HP_RUNS/04-qgap/full/arms/p2l2x20/export/container.np2.c5
O=$HP_RUNS/s31/p2l2x20
mkdir -p $O
PY=$HP_WORK/venvs/train-env/.venv/bin/python
$PY -I $HP_WORK/wt/31/harness/explore31/cost31.py $HP_WORK/upstream/cmix-neif-2.0 $C $O/cost.npz &
bash $HP_REPO/harness/gpu/convert_weights.sh $C $O/state > $O/convert.log 2>&1
wait
tail -3 $O/convert.log
