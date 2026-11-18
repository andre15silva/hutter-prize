#!/bin/bash
#SBATCH -J hp-l1build
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out
# Builds one compressor variant for L1 runs (harness/bin/l1_build.sh).
#
#   sbatch -A $HP_ACCOUNT --export=ALL,SRC=<worktree>/compressor,NAME=02-l1,DEFS="-DL1_HARNESS=1"[,DEBUG_ELF=1] \
#          harness/slurm/l1build.sbatch
#
# REV=<commit> builds that commit of the repository holding SRC (git archive)
# instead of the files as they lie in the worktree at the moment the job starts;
# use it whenever the worktree is being edited.
#
# Result: $HP_WORK/builds/$NAME/{comp9,comp9.unpacked,cmix.unpacked,cmix.unpacked.map,build.env,...}
# About 7 minutes on 8 cores, 4.8 GB (twice that time with DEBUG_ELF=1).
set -euo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${SRC:?}" "${NAME:?}"
HARNESS="${HARNESS:-$HP_REPO/harness}"
OUT="$HP_WORK/builds/$NAME"; mkdir -p "$OUT"
# The build tree lives on node-local disk; only the results go to /proj.
BT="/scratch/local/l1build-$SLURM_JOB_ID"; mkdir -p "$BT"
if [ -n "${REV:-}" ]; then
  TOP=$(git -C "$SRC" rev-parse --show-toplevel); SUB=$(git -C "$SRC" rev-parse --show-prefix)
  REV=$(git -C "$SRC" rev-parse "$REV")
  mkdir -p "$BT/src"; git -C "$TOP" archive "$REV" "${SUB%/}" | tar x -C "$BT/src"
  SRC="$BT/src/${SUB%/}"
fi
# run a private copy of the build script: the one in the worktree may be edited while the job runs
cp "$HARNESS/bin/l1_build.sh" "$BT/l1_build.sh"
/usr/bin/time -v apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 --env DEBUG_ELF="${DEBUG_ELF:-0}" \
  -B /proj -B "$BT" "$HP_SIF" bash "$BT/l1_build.sh" "$SRC" "$BT/out" "${DEFS:-}"
cp -f "$BT"/out/* "$OUT/"
echo "job=$SLURM_JOB_ID" >> "$OUT/build.env"
[ -n "${REV:-}" ] && echo "rev=$REV" >> "$OUT/build.env"
echo "published_comp9_sha256=$(sha256sum "$HP_WORK/data/neif2-published/comp9" | cut -d' ' -f1)" >> "$OUT/build.env"
cat "$OUT/build.env"
rm -rf "$BT"
