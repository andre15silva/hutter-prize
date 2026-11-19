#!/bin/bash
# bind05.sh <slot> <script under harness/gpu, e.g. growth/arm.sh> [<env file>]: writes the launcher
# $HP_WORK/gpu-queue/<slot>.sh (atomically) and copies <env file> to $HP_WORK/gpu-queue/<slot>.env.
# Submit:  sbatch -A $HP_ACCOUNT --gpus=<n> -t <hh:mm:ss> -J hp-gpu-10-<x> --export=ALL,SLOT=<slot> harness/slurm/gpu_slot.sbatch
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
source "$D/../../env.sh"
SLOT="${1:?}"; SCRIPT="${2:?}"; ENVSRC="${3:-}"
bash -n "$D/../$SCRIPT"
if [ -n "$ENVSRC" ]; then bash -n "$ENVSRC"; cp "$ENVSRC" "$HP_WORK/gpu-queue/.$SLOT.env.tmp"; mv "$HP_WORK/gpu-queue/.$SLOT.env.tmp" "$HP_WORK/gpu-queue/$SLOT.env"; fi
sed -e "s|@SLOT@|$SLOT|g" -e "s|@SCRIPT@|$SCRIPT|g" "$D/launcher10.sh.in" > "$HP_WORK/gpu-queue/.$SLOT.sh.tmp"
mv "$HP_WORK/gpu-queue/.$SLOT.sh.tmp" "$HP_WORK/gpu-queue/$SLOT.sh"
echo "bound $HP_WORK/gpu-queue/$SLOT.sh -> harness/gpu/$SCRIPT${ENVSRC:+ (env $ENVSRC)}"
