#!/bin/bash
#SBATCH -J hp13-exit
#SBATCH -p berzelius-cpu
#SBATCH -c 10
#SBATCH -t 02:00:00
# Slot 13: zero-shot early-exit probe (row_exit.cpp) on sampled documents of the c40 package.
#   sbatch exit_probe.sbatch [docs=300] [seed=1]
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
NDOCS=${1:-300}; SEED=${2:-1}
E=$HP_WORK/wt/13/harness/explore13
R=$HP_WORK/runs/13
P=$HP_WORK/pkg/neif2-c40
PY=$HP_WORK/venvs/train-env/.venv/bin/python
U=$HP_WORK/upstream/cmix-neif-2.0
A=/proj/assert-berzelius/users/x_andaf/hutter-prize/harness/analysis
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=/scratch/local/hp13-$SLURM_JOB_ID; mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
run() { apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" "$@"; }
run bash $E/build.sh $HP_WORK/wt/13/compressor $W/row_exit || exit 1
cp $W/row_exit $R/row_exit.$SLURM_JOB_ID
$PY -I $A/row_fixture.py $U $P/pkg $P/priors $W/fx.bin --docs $NDOCS --cap 8192 --seed $SEED | tail -1
S20=$U/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
OUT=$R/exit_${SLURM_JOB_ID}.txt
: > $OUT
jobs_list() {
  for crit in "0.9 99" "0.99 99" "2 4"; do
    c=$(echo $crit | tr ' ' _)
    echo "0 99 $crit $W/d_m0_$c.f32"
    for from in 8 12 14; do echo "2 $from $crit $W/d_m2_${from}_$c.f32"; done
  done
}
jobs_list | xargs -P 10 -L 1 bash -c 'apptainer exec --cleanenv --no-home -B /proj -B '"$W"' '"$HP_SIF"' '"$W"'/row_exit '"$S20"' '"$W"'/fx.bin $0 $1 $2 $3 $4 2>&1 | grep RESULT' >> $OUT
for c in 0.9_99 0.99_99 2_4; do $PY -I $E/exit_mix.py $W/d_m0_$c.f32 $W/d_m2_8_$c.f32 $W/d_m2_12_$c.f32 $W/d_m2_14_$c.f32; done | sed "s|$W/||" | tee $R/mix_${SLURM_JOB_ID}.txt
# timing alone on an otherwise idle allocation, pinned, back to back
for cfg in "0 99 0.9 99" "2 12 0.9 99" "2 8 0.9 99" "0 99 0.9 99"; do
  taskset -c 0 apptainer exec --cleanenv --no-home -B /proj -B $W $HP_SIF $W/row_exit $S20 $W/fx.bin $cfg | grep RESULT | sed 's/^/TIMING /' >> $OUT
done
cat $OUT
exit 0
