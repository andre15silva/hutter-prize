#!/bin/bash
# Slot 27 CPU proxy step:  sbatch -A $HP_ACCOUNT --export=ALL,TAG=<name>,CMDS="<args>[ ;; <args> ...]" kd_proxy.sbatch
# each ';;'-separated element is one kd_proxy.py invocation (run in sequence); --out is set from TAG + index
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=28G
#SBATCH -t 12:00:00
#SBATCH -J s27-kd
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/27-distill/logs/%x-%j.out
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
OUT=$HP_WORK/runs/27-distill
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
cd $HP_WORK/wt/27/harness/slot27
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
