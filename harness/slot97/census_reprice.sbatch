#!/bin/bash
#SBATCH -J hp-97-census
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 01:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/97-crumbs/logs/%x-%j.out
# Slot 97 (c): census income re-pricing on the slot 80 L1 dump (job 18599029).
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
DUMP=${DUMP:-$HP_RUNS/80-slope/80-d-b80wfin/l1_dump.bin}
$HP_WORK/venvs/train-env/.venv/bin/python -I $HP_WORK/wt/97/harness/slot97/census_reprice.py "$DUMP" "$HP_ENWIK9"
