#!/bin/bash
# bind38.sh <SLOT> <script in harness/slot38/gpu> [KEY=VAL ...]: bind a slot-38 GPU job to $HP_WORK/gpu-queue/<SLOT>.sh
# (late binding for harness/slurm/gpu_slot.sbatch). The launcher snapshots harness/gpu, harness/slot33 and
# harness/slot38 of this worktree into the run directory when the job starts, so later edits cannot change it.
set -euo pipefail
SLOT=$1; SCRIPT=$2; shift 2
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
WT=$(cd "$(dirname "$0")/../../.." && pwd)
Q="$HP_WORK/gpu-queue/$SLOT.sh"
{
  echo '#!/bin/bash'
  echo "# Slot 38 launcher (bind38.sh $(date -u +%FT%TZ))"
  echo 'set -euo pipefail'
  echo "WT=$WT"
  echo "SNAP=$HP_WORK/runs/38-prune/snap/$SLOT-\${SLURM_JOB_ID:-manual\$\$}"
  echo 'mkdir -p "$SNAP"; cp -r "$WT/harness/gpu" "$SNAP/gpu"; cp -r "$WT/harness/slot33" "$SNAP/slot33"; cp -r "$WT/harness/slot38" "$SNAP/slot38"; cp "$WT/harness/env.sh" "$SNAP/"'
  echo '( cd "$WT" && git rev-parse HEAD && git status --short harness ) > "$SNAP/VERSION" 2>&1 || true'
  echo 'export HPG="$SNAP/gpu" L33="$SNAP/slot33" L38="$SNAP/slot38"'
  for kv in "$@"; do printf 'export %s=%q\n' "${kv%%=*}" "${kv#*=}"; done
  echo "exec bash \"\$L38/gpu/$SCRIPT\""
} > "$Q.tmp"
mv "$Q.tmp" "$Q"; chmod +x "$Q"
echo "bound $Q"; cat "$Q"
