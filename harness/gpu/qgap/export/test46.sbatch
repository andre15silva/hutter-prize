#!/bin/bash
#SBATCH -p berzelius-cpu
#SBATCH -J hp-46-exptest
#SBATCH -c 2
#SBATCH -t 01:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/46-mixed/logs/exptest-%j.out
# test46.sbatch <case>: slot 46 writer test. case ctl = p2l2x20's v5.c5 through np2w.py (must equal its NP2 container
# byte for byte); case B|C = the synthetic wide state synth<case>.tch through the full export with map<case>.npz.
set -euo pipefail
CASE="${1:?}"
WT=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/46
export HP_GPU_DIR="$WT/harness/gpu"
source "$HP_GPU_DIR/train_env.sh"
hp_train_env "$HP_WORK/pkg/neif2-full/pkg" >/dev/null 2>&1 || true
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
T=$HP_WORK/runs/46-mixed/test; A=$HP_WORK/runs/04-qgap/full/arms/p2l2x20
X="$T/exp-$CASE-$SLURM_JOB_ID"; mkdir -p "$X"
if [ "$CASE" = ctl ]; then
  "$HP_PY" -I "$WT/harness/gpu/qgap/export/np2w.py" np "$A/export/work/v5.c5" "$X/container.np2.c5" k fw np2 dead | tee "$X/np2.log"
  sha256sum "$X/container.np2.c5" "$A/export/container.np2.c5"
  cmp "$X/container.np2.c5" "$A/export/container.np2.c5" && echo "CTL BYTE-IDENTICAL"
else
  bash "$WT/harness/gpu/qgap/export/tch_to_container.sh" "$T/synth$CASE.tch" "$X" "$T/map$CASE.npz" | tee "$X/export.log"
fi
