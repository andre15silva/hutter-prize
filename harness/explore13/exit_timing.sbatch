#!/bin/bash
#SBATCH -J hp13-time
#SBATCH -p berzelius-cpu
#SBATCH -c 2
#SBATCH -t 02:00:00
# Slot 13: serial (one process at a time) wall time of row_exit configurations on the same fixture.
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
E=$HP_WORK/wt/13/harness/explore13; R=$HP_WORK/runs/13; P=$HP_WORK/pkg/neif2-c40
PY=$HP_WORK/venvs/train-env/.venv/bin/python; U=$HP_WORK/upstream/cmix-neif-2.0
A=/proj/assert-berzelius/users/x_andaf/hutter-prize/harness/analysis
W=/scratch/local/hp13-$SLURM_JOB_ID; mkdir -p "$W"; trap 'rm -rf "$W"' EXIT
cp $R/row_exit.18375677 $W/row_exit 2>/dev/null || apptainer exec --cleanenv --no-home -B /proj -B $W $HP_SIF bash $E/build.sh $HP_WORK/wt/13/compressor $W/row_exit
$PY -I $A/row_fixture.py $U $P/pkg $P/priors $W/fx.bin --docs ${1:-150} --cap 8192 --seed 1 | tail -1
S20=$U/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
OUT=$R/timing_${SLURM_JOB_ID}.txt; : > $OUT
for cfg in "0 99 0.99 99" "2 12 0.99 99" "2 14 0.99 99" "2 12 0.9 99" "2 14 0.9 99" "0 99 0.9 99"; do
  apptainer exec --cleanenv --no-home -B /proj -B $W $HP_SIF $W/row_exit $S20 $W/fx.bin $cfg | grep RESULT >> $OUT
done
cat $OUT
