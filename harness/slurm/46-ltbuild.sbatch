#!/bin/bash
#SBATCH -J hp-46-ltbuild
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 01:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/46-mixed/logs/%x-%j.out
# Slot 46 copy of ltbuild.sbatch (slot 04; default SRC = the slot-46 worktree). Loader test: builds the compressor of one commit with ANOTHER
# weight container embedded.  The container is copied over the shipped file
# name in the build's source copy, its FNV-1a 64 is computed here and passed as
# -DFX_WEIGHTS_FNV (src/tf1/weights_id.h), plus -DL1_HARNESS=1 for the
# stop/decode switches unless DEFS says otherwise.
#
#   sbatch -A $HP_ACCOUNT --export=ALL,REV=exp/04-loader,NAME=04-lt-x,CONTAINER=/path/to/container.np2.c5 \
#          harness/slurm/ltbuild.sbatch
#
#   SRC        repository holding REV (default: the worktree of this script's branch)
#   CONTAINER  NP2 container (default: the shipped one in the source)
#   DEFS       extra switches (default "-DL1_HARNESS=1"); the FNV switch is added
#              when CONTAINER is given
#
# Result: $HP_WORK/builds/$NAME/{comp9,comp9.unpacked,build.env,container.fnv,...}
set -euo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${NAME:?}" "${REV:?}"
SRC="${SRC:-$HP_WORK/wt/46/compressor}"
DEFS="${DEFS--DL1_HARNESS=1}"
W=weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
OUT="$HP_WORK/builds/$NAME"; mkdir -p "$OUT"
BT="/scratch/local/ltbuild-$SLURM_JOB_ID"; mkdir -p "$BT/src"
TOP=$(git -C "$SRC" rev-parse --show-toplevel)
REV=$(git -C "$SRC" rev-parse "$REV")
git -C "$TOP" archive "$REV" compressor harness/bin/l1_build.sh | tar x -C "$BT/src"
if [ -n "${CONTAINER:-}" ]; then
  cp -f "$CONTAINER" "$BT/src/compressor/$W"
  FNV=$(python3 -I -c '
import sys
h = 14695981039346656037
for b in open(sys.argv[1], "rb").read():
    h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
print("0x%016xULL" % h)' "$BT/src/compressor/$W")
  DEFS="$DEFS -DFX_WEIGHTS_FNV=$FNV"
  { echo "container=$CONTAINER"; echo "container_bytes=$(stat -c %s "$CONTAINER")";
    echo "container_sha256=$(sha256sum "$CONTAINER" | cut -d' ' -f1)"; echo "container_fnv=$FNV"; } > "$OUT/container.fnv"
else
  echo "container=shipped (source of $REV)" > "$OUT/container.fnv"
fi
cat "$OUT/container.fnv"
/usr/bin/time -v apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 --env DEBUG_ELF=0 \
  -B /proj -B "$BT" "$HP_SIF" bash "$BT/src/harness/bin/l1_build.sh" "$BT/src/compressor" "$BT/out" "$DEFS"
cp -f "$BT"/out/* "$OUT/"
{ echo "job=$SLURM_JOB_ID"; echo "rev=$REV"; } >> "$OUT/build.env"
echo "published_comp9_sha256=$(sha256sum "$HP_WORK/data/neif2-published/comp9" | cut -d' ' -f1)" >> "$OUT/build.env"
cat "$OUT/build.env"
rm -rf "$BT"
