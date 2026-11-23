#!/bin/bash
#SBATCH -J hp29-pol
#SBATCH -p berzelius-cpu
#SBATCH -c 12
#SBATCH -t 02:00:00
# Slot 29: offline analysis of the dump + engine bits of partial-dims policies (approximate conditional MLP up).
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
D=$HP_RUNS/29/dump_18423234
E=$HP_WORK/wt/29/harness/explore29
R=$HP_RUNS/29/pol_${SLURM_JOB_ID}; mkdir -p $R
PY=$HP_WORK/venvs/train-env/.venv/bin/python
U=$HP_WORK/upstream/cmix-neif-2.0
S20=$U/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
B=$HP_RUNS/29/row29b
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
$PY -I $E/analyse.py $D --pd $R/pd64.bin --m 64 > $R/analyse64.txt 2>&1 &
OMP_NUM_THREADS=4 $PY -I $E/analyse.py $D --pd $R/pd96.bin --m 96 > $R/analyse96.txt 2>&1 &
wait
export OMP_NUM_THREADS=1
run() { apptainer exec --cleanenv --no-home -B /proj "$HP_SIF" "$@"; }
{
for m in 64 96; do for f in 0.2 0.3 0.4; do echo "$m frac $f"; done; for z in -2.5 -2.0 -1.5; do echo "$m z $z"; done; done
} | xargs -P 12 -L 1 bash -c 'apptainer exec --cleanenv --no-home -B /proj '"$HP_SIF"' '"$B"' '"$S20"' '"$D"'/fx.bin pd '"$R"'/pd$0.bin $1 $2 | sed "s/^/m=$0 $1=$2 /"' > $R/bits.txt 2>&1
cat $R/analyse64.txt $R/analyse96.txt | grep -v "^     r"
sort $R/bits.txt
