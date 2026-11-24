#!/bin/bash
# bind44.sh <SLOT> [KEY=VAL ...]: bind a slot-44 ladder job (gpu/ladder44.sh) to $HP_WORK/gpu-queue/<SLOT>.sh (late
# binding for harness/slurm/gpu_slot.sbatch). KEY=VAL: MODE=smoke|main, ARMS="...", PER_GPU=N, S44_SEL_IMPL=flex|dense.
# The launcher snapshots harness/gpu, harness/slot33 and harness/slot44 of this worktree into the run directory when
# the job starts, so later edits cannot change a running job.
set -euo pipefail
SLOT=$1; shift
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
WT=$(cd "$(dirname "$0")/../../.." && pwd)
Q="$HP_WORK/gpu-queue/$SLOT.sh"
{
  echo '#!/bin/bash'
  echo "# Slot 44 ladder launcher (bind44.sh $(date -u +%FT%TZ))"
  echo 'set -euo pipefail'
  echo "WT=$WT"
  echo "SNAP=$HP_WORK/runs/44-ladder/snap/$SLOT-\${SLURM_JOB_ID:-manual\$\$}"
  echo 'mkdir -p "$SNAP"; cp -r "$WT/harness/gpu" "$SNAP/gpu"; cp -r "$WT/harness/slot33" "$SNAP/slot33"; cp -r "$WT/harness/slot44" "$SNAP/slot44"; cp "$WT/harness/env.sh" "$SNAP/"'
  echo '( cd "$WT" && git rev-parse HEAD && git status --short harness ) > "$SNAP/VERSION" 2>&1 || true'
  echo 'export HPG="$SNAP/gpu" L33="$SNAP/slot33" L44="$SNAP/slot44"'
  for kv in "$@"; do printf 'export %s=%q\n' "${kv%%=*}" "${kv#*=}"; done
  echo 'exec bash "$L44/gpu/ladder44.sh"'
} > "$Q.tmp"
mv "$Q.tmp" "$Q"; chmod +x "$Q"
echo "bound $Q"; cat "$Q"
