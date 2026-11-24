#!/bin/bash
#SBATCH -A berzelius-2026-259
#SBATCH -p berzelius-cpu
#SBATCH -J hp-q04-exparm
#SBATCH -c 2
#SBATCH -t 01:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/46-mixed/logs/export-%j.out
# export_arm.sbatch <arm dir>: the final model of one slot-04 QAT arm (<arm>/train/model.tch, grid <arm>/cfg.json
# "mixed") -> NP2 container in <arm>/export/ (tch_to_container.sh, snapshotted into <arm>/export/scripts first).
set -euo pipefail
A="${1:?arm dir}"; M="${2:-$A/train/model.tch}"; X="$A/${3:-export}"   # optional: another model (milestone) and out subdir
WT="${EXPORT_WT:-/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/46}"
export HP_GPU_DIR="$WT/harness/gpu"
source "$HP_GPU_DIR/train_env.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p "$X/scripts"
cp -r "$WT/harness/gpu/qgap/export/." "$X/scripts/"; rm -rf "$X/scripts/__pycache__"
NPZ="$("$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["mixed"])' "$A/cfg.json")"
T0=$(date +%s)
bash "$X/scripts/tch_to_container.sh" "$M" "$X" "$NPZ" | tee "$X/export.log"
grep '^CONTAINER' "$X/export.log" | tail -1 > "$X/CONTAINER"
echo "export_s $(( $(date +%s) - T0 )) model $M" | tee -a "$X/CONTAINER"
