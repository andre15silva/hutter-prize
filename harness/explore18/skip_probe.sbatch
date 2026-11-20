#!/bin/bash
#SBATCH -J hp18-skip
#SBATCH -p berzelius-cpu
#SBATCH -c 8
#SBATCH -t 01:30:00
# Slot 18: zero-shot whole-row skip probe (row_skip.cpp) on sampled documents of the c40 package (same fixture
# as slot 13: 300 docs, cap 8192, seed 1).   sbatch skip_probe.sbatch [docs=300] [seed=1]
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
NDOCS=${1:-300}; SEED=${2:-1}
E=$HP_WORK/wt/18/harness/explore18
R=$HP_WORK/runs/18
P=$HP_WORK/pkg/neif2-c40
PY=$HP_WORK/venvs/train-env/.venv/bin/python
U=$HP_WORK/upstream/cmix-neif-2.0
A=/proj/assert-berzelius/users/x_andaf/hutter-prize/harness/analysis
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=/scratch/local/hp18-$SLURM_JOB_ID; mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" bash $E/build.sh $HP_WORK/wt/18/compressor $W/row_skip || exit 1
$PY -I $A/row_fixture.py $U $P/pkg $P/priors $W/fx.bin --docs $NDOCS --cap 8192 --seed $SEED | tail -1
S20=$U/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
OUT=$R/skip_${SLURM_JOB_ID}.txt
: > $OUT
# label mode thr mcmin comb
cat > $W/arms <<'A'
base 0 0.99 99 0
p99 1 0.99 99 0
p999 1 0.999 99 0
p90 1 0.9 99 0
mc15 1 2 15 0
mc8 1 2 8 0
p99mc15 1 0.99 15 0
A
xargs -P 7 -L 1 bash -c 'apptainer exec --cleanenv --no-home -B /proj -B '"$W"' '"$HP_SIF"' '"$W"'/row_skip '"$S20"' '"$W"'/fx.bin $1 $2 $3 $4 '"$W"'/d_$0.bin 2>&1 | grep RESULT | sed "s/^/$0 /"' < $W/arms >> $OUT
for lab in p99 p999 p90 mc15 mc8 p99mc15; do
  $PY -I $E/skip_mix.py $W/d_base.bin $W/d_$lab.bin $lab
done | tee -a $OUT
cp $W/d_*.bin $R/ 2>/dev/null
cat $OUT
exit 0
