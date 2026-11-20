#!/bin/bash
#SBATCH -J hp12-bench
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 01:00:00
# Slot 12: one-thread CPU training throughput of a cmix-neif-2.0-shaped transformer (pinned to one core).
set -uo pipefail
PY=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/venvs/train-env/.venv/bin/python
B=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/12/harness/explore/12/cpu_train_bench.py
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
lscpu | grep "Model name"
CORE=$(taskset -pc $$ | awk -F: '{print $2}' | tr ',' '\n' | head -1 | cut -d- -f1)
for args in "--seq 2048 --steps 4 --qat" "--seq 2048 --steps 4" "--seq 2048 --steps 4 --qat --nokda" "--seq 2048 --steps 4 --nokda" "--seq 512 --steps 5 --qat --nokda"; do
  echo "== $args"; taskset -c $CORE $PY $B $args 2>&1 | grep -E "params|RESULT|FORWARD"
done
