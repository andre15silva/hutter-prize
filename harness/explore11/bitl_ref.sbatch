#!/bin/bash
#SBATCH -J hp11-bref
#SBATCH -p berzelius-cpu
#SBATCH -c 8
#SBATCH -t 01:00:00
# Slot 11: the shipped text-1 BITLSTM weights (trained by upstream on all of text 1) replayed on the slice: whole slice and held-out 20 %.
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
PY=$HP_WORK/venvs/train-env/.venv/bin/python; B=$HP_WORK/wt/11/harness/explore11/bitl; S=$HP_WORK/runs/11/trace/store
export OMP_NUM_THREADS=8
R0=$(sed -n 's/.*r0=\([0-9]*\).*/\1/p' $S/meta.txt); R1=$(sed -n 's/.* r1=\([0-9]*\).*/\1/p' $S/meta.txt)
TT=$(( R0 + (R1 - R0) * 4 / 5 / 1024 * 1024 ))
X=$HP_WORK/upstream/cmix-neif-2.0/training/bitl/record/text1.nblb
$PY -I $B/tb_eval.py $S $R0 $R1 32 $X --f32 --k 4,3,2 --device cpu
$PY -I $B/tb_eval.py $S $TT $R1 32 $X --f32 --k 4,3,2 --device cpu
