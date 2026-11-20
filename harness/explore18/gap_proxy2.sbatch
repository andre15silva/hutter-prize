#!/bin/bash
#SBATCH -J hp18-gap2
#SBATCH -p berzelius-cpu
#SBATCH -c 64
#SBATCH -t 02:00:00
# Slot 18 attempt 3b: two seeds per arm at the candidate rule (prior max >= THR), to see seed noise.
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
THR=${1:-0.996}; STEPS=${2:-3000}
E=$HP_WORK/wt/18/harness/explore18; R=$HP_WORK/runs/18/gap-$SLURM_JOB_ID; mkdir -p $R
PY=$HP_WORK/venvs/train-env/.venv/bin/python
export TMPDIR=/scratch/local/hp18g-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=16
$PY -I -c "import sys; sys.path.insert(0,'$E'); import gap_proxy as g; t,p,f=g.load(g.P,$THR); print('rows',len(f),'flag share',f.mean())"
for s in 1 2; do for a in A B; do SEED=$s $PY -I $E/gap_proxy.py $a $R/$a$s.pt $THR $STEPS > $R/train$a$s.log 2>&1 & done; done
wait
for s in 1 2; do OMP_NUM_THREADS=64 $PY -I $E/gap_proxy.py --eval $R/A$s.pt $R/B$s.pt $THR | sed "s/^/seed$s /" | tee -a $R/eval.txt; done
