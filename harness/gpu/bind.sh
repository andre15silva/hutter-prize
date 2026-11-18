#!/bin/bash
# bind.sh <slot> <script in harness/gpu> <run dir name under $HP_WORK/runs>: writes the launcher
# $HP_WORK/gpu-queue/<slot>.sh for a late-bound GPU job (atomically: the job may start at any moment).
set -euo pipefail
source "$(dirname "$0")/../env.sh"
SLOT="${1:?}"; SCRIPT="${2:?}"; RUNDIR="${3:?}"
[ -s "$(dirname "$0")/$SCRIPT" ] && bash -n "$(dirname "$0")/$SCRIPT"
sed -e "s|@SLOT@|$SLOT|g" -e "s|@SCRIPT@|$SCRIPT|g" -e "s|@RUNDIR@|$RUNDIR|g" "$(dirname "$0")/launcher.sh.in" \
  > "$HP_WORK/gpu-queue/.$SLOT.sh.tmp"
mv "$HP_WORK/gpu-queue/.$SLOT.sh.tmp" "$HP_WORK/gpu-queue/$SLOT.sh"
echo "bound $HP_WORK/gpu-queue/$SLOT.sh -> harness/gpu/$SCRIPT (runs in $HP_WORK/runs/$RUNDIR/<job id>)"
