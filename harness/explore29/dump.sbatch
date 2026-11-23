#!/bin/bash
#SBATCH -J hp29-dump
#SBATCH -p berzelius-cpu
#SBATCH -c 12
#SBATCH -t 01:30:00
# Slot 29: fixture from the full package (sampled documents over the whole stream), baseline bits and
# a dump of MLP-up inputs/outputs for every k-th row plus the up arenas.
#   sbatch dump.sbatch [docs=200] [seed=29] [every=40]
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
NDOCS=${1:-200}; SEED=${2:-29}; EVERY=${3:-40}
E=$HP_WORK/wt/29/harness/explore29
R=$HP_RUNS/29/dump_${SLURM_JOB_ID}; mkdir -p $R
P=$HP_WORK/pkg/neif2-full
PY=$HP_WORK/venvs/train-env/.venv/bin/python
U=$HP_WORK/upstream/cmix-neif-2.0
A=/proj/assert-berzelius/users/x_andaf/hutter-prize/harness/analysis
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=/scratch/local/hp29-$SLURM_JOB_ID; mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" bash $E/build.sh $HP_WORK/wt/29/compressor $W/row29 || exit 1
cp $W/row29 $R/row29
$PY -I $A/row_fixture.py $U $P/pkg $P/priors $R/fx.bin --docs $NDOCS --cap 8192 --seed $SEED | tail -2
S20=$U/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
run() { apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" "$@"; }
run $W/row29 $S20 $R/fx.bin base > $R/base.txt 2>&1 &
run $W/row29 $S20 $R/fx.bin dump $EVERY $R/mlp.bin $R/arena.bin > $R/dump.txt 2>&1 &
wait
cat $R/base.txt $R/dump.txt | grep RESULT
ls -la $R
