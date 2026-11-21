#!/bin/bash
#SBATCH -p berzelius-cpu
#SBATCH -c 16
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -J s22-fold
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/22/fold_%x_%j.out
# usage: sbatch --export=ALL,ARM=orig,SEED=1,EXTRA="" sepfold_proxy.sbatch
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
cd $HP_WORK/wt/22/harness/explore22
$HP_WORK/venvs/train-env/.venv/bin/python -I sepfold_proxy.py --stream $HP_WORK/pkg/neif2-full/pkg/ppmd-bytes.uint8 \
  --bitmap $HP_WORK/pkg/neif2-full/pkg/vocab-bitmap.u8 --arm $ARM --seed $SEED --threads 16 \
  --out $HP_RUNS/22/fold_${ARM}_s${SEED}${TAG}.json $EXTRA
