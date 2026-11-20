#!/bin/bash
#SBATCH -J hp11-btrain
#SBATCH -p berzelius-cpu
#SBATCH -c 8
#SBATCH -t 04:00:00
# Slot 11: train a BITLSTM head on the first 80 % of the text-1 slice (CPU), evaluate frozen on the held-out 20 %.
#   sbatch bitl_train.sbatch <tag> <cells> <nhid> [epochs=32] [batch=64]
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
TAG=$1; C=$2; NH=$3; EP=${4:-32}; BS=${5:-64}
PY=$HP_WORK/venvs/train-env/.venv/bin/python; B=$HP_WORK/wt/11/harness/explore11/bitl; S=$HP_WORK/runs/11/trace/store
O=$HP_WORK/runs/11/train; mkdir -p $O
export OMP_NUM_THREADS=8
R0=$(sed -n 's/.*r0=\([0-9]*\).*/\1/p' $S/meta.txt); R1=$(sed -n 's/.* r1=\([0-9]*\).*/\1/p' $S/meta.txt)
TT=$(( R0 + (R1 - R0) * 4 / 5 / 1024 * 1024 ))
echo "train [$R0,$TT) eval [$TT,$R1)"
$PY -I $B/tb_train.py $S $R0 $TT $O/$TAG --cells $C --nhid $NH --device cpu --threads 8 --batch $BS --epochs $EP \
   --eval-every 8 --blobs $EP 2>&1 | grep -v "^\s*$" | tail -12
$PY -I $B/tb_eval.py $S $TT $R1 $C $O/${TAG}_best.nblb --nhid $NH --f32 --k 4,3 --device cpu
