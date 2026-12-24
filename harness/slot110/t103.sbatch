#!/bin/bash
#SBATCH -J hp-110-t103
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem 15G
#SBATCH -t 01:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/110-gates/logs/%x-%j.out
# Slot 110 gate 4 (T103 stage 0): prefix-support bit mass on slot 43's per-byte final-coder dump (to 19.8 %).
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
WT=$HP_WORK/wt/110
OUT=$HP_WORK/runs/110-gates/t103/$SLURM_JOB_ID; mkdir -p "$OUT"
PY=$HP_WORK/venvs/train-env/.venv/bin/python
DUMP=${DUMP:-$HP_WORK/runs/43-replay/dump/l1_dump.bin}
{ echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "dump=$DUMP"; echo "src_git=$(git -C $WT rev-parse HEAD)"; } | tee "$OUT/run.env"
/usr/bin/time -v $PY $WT/harness/slot110/t103.py "$DUMP" "$OUT/t103.json" 2>&1 | tee "$OUT/t103.log"
echo "done $(date -u +%FT%TZ)"
