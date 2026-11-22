#!/bin/bash
# bind28.sh <slot> <env file>: writes $HP_WORK/gpu-queue/<slot>.sh (launcher) and <slot>.env, atomically.
# Submit: sbatch -A $HP_ACCOUNT --gpus=4 -C <thin|fat> -t <hh:mm:ss> -J hp-gpu-28-<x> --export=ALL,SLOT=<slot> $HP_REPO/harness/slurm/gpu_slot.sbatch
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
source "$D/../../env.sh"
SLOT="${1:?}"; ENVSRC="${2:?}"
bash -n "$D/arm28.sh"; bash -n "$ENVSRC"
cp "$ENVSRC" "$HP_WORK/gpu-queue/.$SLOT.env.tmp"; mv "$HP_WORK/gpu-queue/.$SLOT.env.tmp" "$HP_WORK/gpu-queue/$SLOT.env"
sed -e "s|@SLOT@|$SLOT|g" "$D/launcher28.sh.in" > "$HP_WORK/gpu-queue/.$SLOT.sh.tmp"
mv "$HP_WORK/gpu-queue/.$SLOT.sh.tmp" "$HP_WORK/gpu-queue/$SLOT.sh"
echo "bound $HP_WORK/gpu-queue/$SLOT.sh (env $ENVSRC)"
