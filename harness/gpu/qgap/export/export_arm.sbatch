#!/bin/bash
#SBATCH -A berzelius-2026-259
#SBATCH -p berzelius-cpu
#SBATCH -J hp-q04-exparm
#SBATCH -c 2
#SBATCH -t 01:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/04-qgap/export-test/arm-%j.out
# export_arm.sbatch <arm dir>: the final model of one slot-04 QAT arm (<arm>/train/model.tch, grid <arm>/cfg.json
# "mixed") -> NP2 container in <arm>/export/ (tch_to_container.sh, snapshotted into <arm>/export/scripts first).
set -euo pipefail
A="${1:?arm dir}"
WT=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/04-qgap
export HP_GPU_DIR="$WT/harness/gpu"
source "$HP_GPU_DIR/train_env.sh"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
mkdir -p "$A/export/scripts"
cp -r "$WT/harness/gpu/qgap/export/." "$A/export/scripts/"; rm -rf "$A/export/scripts/__pycache__"
NPZ="$("$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["mixed"])' "$A/cfg.json")"
T0=$(date +%s)
bash "$A/export/scripts/tch_to_container.sh" "$A/train/model.tch" "$A/export" "$NPZ" | tee "$A/export/export.log"
grep '^CONTAINER' "$A/export/export.log" | tail -1 > "$A/export/CONTAINER"
echo "export_s $(( $(date +%s) - T0 ))" | tee -a "$A/export/CONTAINER"
