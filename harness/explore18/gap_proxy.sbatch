#!/bin/bash
#SBATCH -J hp18-gap
#SBATCH -p berzelius-cpu
#SBATCH -c 32
#SBATCH -t 03:00:00
# Slot 18 attempt 3: CPU proxy of retrained vs zero-shot context damage from eliding confident rows.
#   sbatch gap_proxy.sbatch [thr=0.99] [steps=3000]
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
THR=${1:-0.99}; STEPS=${2:-3000}
E=$HP_WORK/wt/18/harness/explore18; R=$HP_WORK/runs/18/gap-$SLURM_JOB_ID; mkdir -p $R
PY=$HP_WORK/venvs/train-env/.venv/bin/python
export TMPDIR=/scratch/local/hp18g-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=16
$PY -I -c "import sys; sys.path.insert(0,'$E'); import gap_proxy as g; t,p,f=g.load(g.P,$THR); print('rows',len(f),'flag share',f.mean())"
$PY -I $E/gap_proxy.py A $R/A.pt $THR $STEPS > $R/trainA.log 2>&1 &
$PY -I $E/gap_proxy.py B $R/B.pt $THR $STEPS > $R/trainB.log 2>&1 &
wait
tail -2 $R/trainA.log $R/trainB.log
OMP_NUM_THREADS=32 $PY -I $E/gap_proxy.py --eval $R/A.pt $R/B.pt $THR | tee $R/eval.txt
