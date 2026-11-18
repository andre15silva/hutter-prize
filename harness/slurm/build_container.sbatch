#!/bin/bash
#SBATCH -J hp-container
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Builds the Apptainer image (must run on a compute node per Berzelius policy),
# then builds the cmix-neif-2.0 baseline compressor inside it and compares the
# result with the published binary.
set -euo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
mkdir -p "$HP_WORK/containers" "$HP_WORK/builds/neif2-ref"
export APPTAINER_TMPDIR="/scratch/local/apptainer-tmp-$SLURM_JOB_ID"
export APPTAINER_CACHEDIR="/scratch/local/apptainer-cache-$SLURM_JOB_ID"
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
if [ ! -s "$HP_SIF" ] || [ "${REBUILD_SIF:-0}" = 1 ]; then
  apptainer build --fakeroot --force "$HP_SIF.tmp" "$HP_REPO/harness/container/hp-build.def"
  mv -f "$HP_SIF.tmp" "$HP_SIF"
fi
ls -la "$HP_SIF"
cd "$HP_WORK/builds/neif2-ref"
rm -f comp9
/usr/bin/time -v apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj "$HP_SIF" \
  bash "$HP_WORK/upstream/cmix-neif-2.0/build.sh"
echo "built:     $(sha256sum comp9)"
echo "published: $(sha256sum "$HP_WORK/data/neif2-published/comp9")"
ls -la comp9 "$HP_WORK/data/neif2-published/comp9"
