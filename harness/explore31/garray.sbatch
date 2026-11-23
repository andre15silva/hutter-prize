#!/bin/bash
#SBATCH -J hp31-grad
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s31/logs/grad-%A_%a.out
# Slot 31: gradient shards.  RUN=<dir name>; task i < NMID: mode mid shard i (K-FAC factors on shards < NKFAC);
# task i >= NMID: mode true shard i-NMID.  250k scored positions per shard, 20 shards in the document sample.
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
hp_train_env $HP_RUNS/s31/pkg
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
S=$HP_RUNS/s31/p2l2x20/state
O=$HP_RUNS/s31/${RUN:?}
mkdir -p $O
cd $HP_T3/tree
i=$SLURM_ARRAY_TASK_ID
NMID=${NMID:-20}; NKFAC=${NKFAC:-4}; NSH=${NSH:-20}; TOK=${TOK:-250000}
if [ $i -lt $NMID ]; then MODE=mid; SH=$i; else MODE=true; SH=$((i - NMID)); fi
KF=""; [ $MODE = mid ] && [ $SH -lt $NKFAC ] && KF="--kfac"
[ -s $O/${MODE}_$SH.pt ] && { echo "exists"; exit 0; }
$HP_PY $HP_WORK/wt/31/harness/explore31/grad31.py --state $S/strict.tch --qrow $S/qrow.npz --cfg $S/arch.json \
  --mode $MODE --shard $SH --nshards $NSH --tokens-per-shard $TOK --threads 4 $KF ${EXTRA:-} --out $O/${MODE}_$SH.pt 2>&1 \
  | grep --line-buffered -v "Warning\|warn\|nvml\|_cpu_device"
