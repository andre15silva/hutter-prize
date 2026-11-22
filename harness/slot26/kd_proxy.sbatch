#!/bin/bash
# Slot 26 CPU proxy: sbatch -A $HP_ACCOUNT -c <cores> --export=ALL,TAG=<name>,CMDS="<args> ;; <args>" kd_proxy.sbatch
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH -J s26-kd
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/26-distill/logs/%x-%j.out
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
OUT=$HP_WORK/runs/26-distill
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd $HP_WORK/wt/26/harness/slot26
git rev-parse HEAD || true
echo "tag=$TAG node=$(hostname) start=$(date -u +%FT%TZ)"
i=0
IFS=$'\n'
for c in $(echo "$CMDS" | sed 's/ ;; /\n/g'); do
  echo "== [$i] $c"
  eval "$HP_WORK/venvs/train-env/.venv/bin/python -I kd_proxy.py --data $HP_ENWIK9 $c --out $OUT/${TAG}_${i}.json"
  i=$((i+1))
done
echo "end=$(date -u +%FT%TZ)"
