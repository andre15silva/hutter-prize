#!/bin/bash
#SBATCH -A berzelius-2026-371
#SBATCH -J hp106-j038
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 00:45:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/106-gates/logs/%x-%j.out
# eval106.sbatch <out.json> [extra args]: J038 zero-shot activation arms on b80w_fin (CPU slice)
set -euo pipefail
OUT="${1:?out json}"; shift
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
hp_train_env $HP_RUNS/s31/pkg
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
B=${B_DIR:-$HP_RUNS/80-bundle/b80w_fin}
cd $HP_T3/tree
$HP_PY /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/106/harness/slot106/eval106.py \
  --cfg $B/export/work/cfg.json --state $B/train/milestones/e0001/model.tch \
  --qrow $HP_RUNS/04-qgap/full/arms/b80w/init/mixed_q7.npz --threads ${SLURM_CPUS_PER_TASK:-8} --out "$OUT" "$@" \
  2>&1 | grep --line-buffered -v -i -E "warning|raw_cnt"
