#!/bin/bash
#SBATCH -J hp-package
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 12
#SBATCH -t 14:00:00
#SBATCH -o logs/%x-%j.out
# Builds the transformer training package (coder stream, fed-row dump, PPMd priors) with the
# upstream recipe training/tf/2_package/build_package.sh, entirely inside the build container.
#
#   sbatch -A $HP_ACCOUNT --export=ALL,TAG=neif2-full                       harness/slurm/build_package.sbatch
#   sbatch -A $HP_ACCOUNT --export=ALL,TAG=neif2-probe,PREFIX=20000000 -t 02:00:00 -c 8 harness/slurm/build_package.sbatch
#
# ENTRY  compressor source tree to dump from (default: the unmodified upstream cmix-neif-2.0)
# PREFIX optional: only the first PREFIX bytes of the stream (probe package)
# Work happens on node-local NVMe; the package, priors and logs are copied to $HP_WORK/pkg/$TAG.
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${TAG:?}"
ENTRY="${ENTRY:-$HP_WORK/upstream/cmix-neif-2.0}"
PY="${PYTHON_TORCH:-$HP_WORK/venvs/train-env/.venv/bin/python}"
OUT="$HP_WORK/pkg/$TAG"; mkdir -p "$OUT"
W="/scratch/local/hp-pkg-$SLURM_JOB_ID"; mkdir -p "$W/work" "$W/tmp"
save_logs() { mkdir -p "$OUT/logs"; cp -r "$W/work/logs/." "$OUT/logs/" 2>/dev/null; du -sh "$W/work"/* 2>/dev/null > "$OUT/logs/du.txt"; }
trap 'save_logs; rm -rf "$W"' EXIT
echo "node=$(hostname) entry=$ENTRY prefix=${PREFIX:-full} start=$(date -u +%FT%TZ)"
# Stage the source tree on node-local disk: upstream's scripts use "cp -a", which fails when the
# source lies on the project file system (its ACLs cannot be preserved on local disk).
mkdir -p "$W/entry"; (cd "$ENTRY" && tar cf - --exclude=./.git .) | tar xf - -C "$W/entry"
ENTRY_SRC="$ENTRY"; ENTRY="$W/entry"
df -h /scratch/local | tail -1
T0=$(date +%s)
apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B "$W" -B "$W/tmp:/tmp" --pwd "$W" \
  --env ENTRY="$ENTRY" --env ENWIK9="$HP_ENWIK9" \
  --env DICT="$ENTRY/dictionary/english.dic" \
  --env ORDER="$ENTRY/src/readalike_prepr/data/new_article_order" \
  --env WORK="$W/work" --env PYTHON_TORCH="$PY" --env PY_THREADS=8 --env JOBS=8 \
  ${PREFIX:+--env PREFIX="$PREFIX"} \
  "$HP_SIF" bash "$ENTRY/training/tf/2_package/build_package.sh"
RC=$?
echo "build_package exit=$RC wall_s=$(( $(date +%s) - T0 ))"
ls -la "$W/work" "$W/work/pkg" "$W/work/priors" 2>/dev/null
if [ $RC -eq 0 ]; then
  for d in pkg priors bed; do
    [ -d "$W/work/$d" ] && { mkdir -p "$OUT/$d"; cp -r --sparse=always "$W/work/$d/." "$OUT/$d/" && echo "copied $d: $(du -sh "$OUT/$d" | cut -f1)"; }
  done
  ( cd "$OUT" && find pkg priors -type f -size +1M -print0 | xargs -0 -P 8 -n 1 sha256sum > SHA256SUMS.big 2>/dev/null )
  echo "done $(date -u +%FT%TZ)" > "$OUT/DONE"
fi
exit $RC
