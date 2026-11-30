#!/bin/bash
# (slot 80: the launcher template already snapshots wt/80 into runs/80-bundle/snap)
# bind40.sh <slot> <script under harness/gpu, e.g. fp32fin/fp32fin.sh> [<env file>]: as slot 04's bind04.sh, but the
# launcher snapshots THIS worktree (exp/40-fp32-finish) into $HP_WORK/runs/40-fp32/snap/.
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
source "$D/../../env.sh"
SLOT="${1:?}"; SCRIPT="${2:?}"; ENVSRC="${3:-}"
bash -n "$D/../$SCRIPT"
if [ -n "$ENVSRC" ]; then bash -n "$ENVSRC"; cp "$ENVSRC" "$HP_WORK/gpu-queue/.$SLOT.env.tmp"; mv "$HP_WORK/gpu-queue/.$SLOT.env.tmp" "$HP_WORK/gpu-queue/$SLOT.env"; fi
sed -e "s|@SLOT@|$SLOT|g" -e "s|@SCRIPT@|$SCRIPT|g" \
  "$D/../qgap/launcher04.sh.in" > "$HP_WORK/gpu-queue/.$SLOT.sh.tmp"
mv "$HP_WORK/gpu-queue/.$SLOT.sh.tmp" "$HP_WORK/gpu-queue/$SLOT.sh"
echo "bound $HP_WORK/gpu-queue/$SLOT.sh -> harness/gpu/$SCRIPT${ENVSRC:+ (env $ENVSRC)}"
