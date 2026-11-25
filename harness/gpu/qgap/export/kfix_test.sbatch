#!/bin/bash
#SBATCH -A berzelius-2026-259
#SBATCH -p berzelius-cpu
#SBATCH -J hp-q04-kfix
#SBATCH -c 2
#SBATCH -t 01:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/04-qgap/export-test/kfix-%j.out
# np2_kfix.py: (1) on the shipped weights' v5 it must reproduce the shipped container byte for byte; (2) on l3x20's v5
# (upstream writer died: stream B too short for K) it must write a container that reads back bit-identically.
set -euo pipefail
WT=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/04-qgap
export HP_GPU_DIR="$WT/harness/gpu"; source "$HP_GPU_DIR/train_env.sh"
R="$HP_RUNS/04-qgap/export-test/kfix-$SLURM_JOB_ID"; mkdir -p "$R"; cp "$WT/harness/gpu/qgap/export/np2_kfix.py" "$R/"
"$HP_PY" -I "$R/np2_kfix.py" np "$HP_RUNS/04-qgap/export-test/18347685/strict/work/v5.c5" "$R/shipped.np2.c5" k fw np2 dead
sha256sum "$R/shipped.np2.c5" "$HP_BASE_CONTAINER"
"$HP_PY" -I "$R/np2_kfix.py" np "$HP_RUNS/04-qgap/full/arms/l3x20/export/work/v5.c5" "$R/l3x20.np2.c5" k fw np2 dead
ls -l "$R"
