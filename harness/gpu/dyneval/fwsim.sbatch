#!/bin/bash
#SBATCH -J hp-07-fwsim
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 01:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/07-dyneval/logs/%x-%j.out
# Slot 07: CPU replay of the coder's fast-weight head on a dyneval capture + additivity proxy.
#   sbatch -A $HP_ACCOUNT --export=ALL,SLICEDIR=<run dir>/<slice>,T0=<fw updates before slice> fwsim.sbatch
set -euo pipefail
: "${SLICEDIR:?}" "${T0:?}"
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
PY=$HP_WORK/venvs/train-env/.venv/bin/python
SNAP=$SLICEDIR/fwsim-snap-$SLURM_JOB_ID; mkdir -p $SNAP
cp /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/07-dyneval/harness/gpu/dyneval/fwsim.py $SNAP/
OMP_NUM_THREADS=2 $PY -I $SNAP/fwsim.py $SLICEDIR/capture.capture.npz $HP_WORK/train/state/neif2-shipped/strict.tch \
  $SLICEDIR/fwsim.json --t0 $T0 --warm 0.2
