#!/bin/bash
#SBATCH -J hp-47-conv
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 3
#SBATCH -t 01:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/47-fw-head/logs/%x-%j.out
# Slot 47: convert slot 07's A19/B150 captures (shipped model) into fwrep records; baseline replay of both.
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
PY=$HP_WORK/venvs/train-env/.venv/bin/python
H=$HP_WORK/wt/47/harness/fwhead
C=$HP_WORK/runs/47-fw-head/cap; mkdir -p $C
for s in A19 B150; do
  [ -s $C/$s.rec ] || OMP_NUM_THREADS=3 $PY -I $H/cap2rec.py $HP_WORK/runs/07-dyneval/p1/$s/capture.capture.npz \
     $HP_WORK/train/state/neif2-shipped/strict.tch $C/$s.rec $C/ship.params
done
$H/fwrep --rows $C/A19.rec --params $C/ship.params --t0 21000000 --warm 0.2 --out $C/A19.base.lpf &
$H/fwrep --rows $C/B150.rec --params $C/ship.params --t0 150000000 --warm 0.2 --out $C/B150.base.lpf &
wait
