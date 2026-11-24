#!/bin/bash
#SBATCH -J hp35-gptq
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 02:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s35/logs/gptq-%j.out
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
hp_train_env $HP_RUNS/s31/pkg
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
S=$HP_RUNS/s31/p2l2x20/state
ARM=$HP_WORK/runs/04-qgap/full/arms/p2l2x20
mkdir -p $HP_RUNS/s35/gptq
cd $HP_T3/tree
$HP_PY $HP_WORK/wt/35/harness/explore35/gptq35.py --cfg $S/arch.json --strict $S/strict.tch --qrow-strict $S/qrow.npz \
  --latent $ARM/train/model.tch --qrow-latent $ARM/init/mixed_q7.npz --out $HP_RUNS/s35/gptq/codes_$SLURM_JOB_ID "$@" 2>&1 \
  | grep --line-buffered -v -i -E "warning|raw_cnt"
