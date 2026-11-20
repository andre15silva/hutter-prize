#!/bin/bash
# bind12.sh <slot>: binds $HP_WORK/gpu-queue/<slot>.sh to slot 12's ftrec.sh. At job start the launcher snapshots
# harness/gpu of the MAIN worktree and harness/explore/12/gpu of this worktree into runs/e12/snap/<slot>-<job>.
#   then: sbatch -A $HP_ACCOUNT --gpus=1 -t 05:00:00 -J hp-gpu-12 --export=ALL,SLOT=<slot> harness/slurm/gpu_slot.sbatch
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
source "$D/../../../env.sh"
SLOT="${1:?}"
bash -n "$D/ftrec.sh"
cat > "$HP_WORK/gpu-queue/.$SLOT.sh.tmp" <<EOF
#!/bin/bash
set -euo pipefail
SNAP=$HP_WORK/runs/e12/snap/$SLOT-\${SLURM_JOB_ID:-manual\$\$}
mkdir -p "\$SNAP"
cp -r $HP_REPO/harness/gpu "\$SNAP/gpu"; cp $HP_REPO/harness/env.sh "\$SNAP/"
cp -r $D "\$SNAP/x12"
( cd $D && git rev-parse HEAD && git status --short . ) > "\$SNAP/VERSION" 2>&1 || true
export HPG="\$SNAP/gpu" X12="\$SNAP/x12"
exec bash "\$X12/ftrec.sh"
EOF
mv "$HP_WORK/gpu-queue/.$SLOT.sh.tmp" "$HP_WORK/gpu-queue/$SLOT.sh"
echo "bound $HP_WORK/gpu-queue/$SLOT.sh -> $D/ftrec.sh"
