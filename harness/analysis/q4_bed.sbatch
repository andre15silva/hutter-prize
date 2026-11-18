#!/bin/bash
#SBATCH -J hp03-bed
#SBATCH -p berzelius-cpu
#SBATCH -c 4
#SBATCH -t 00:40:00
# Q4: the "bed run" of training/tf/1_dump/README.md sections 0-1 of cmix-neif-2.0 (unmodified
# upstream source + its trainmodes.patch, TRAIN_MODE 4): writes the coder stream
# censpruef_strom.bin (501,062,281 B, sha256 c35d3073...) and the canonical stream.
# Source staged on node-local disk (upstream scripts use cp -a); only the two streams and the
# census pseudo article are copied to $HP_WORK/runs/03-anatomy/bed/.
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
OUT=$HP_WORK/runs/03-anatomy/bed; mkdir -p "$OUT"
W=/scratch/local/hp03-$SLURM_JOB_ID; mkdir -p "$W/entry" "$W/tools" "$W/bed" "$W/tmp"
trap 'rm -rf "$W"' EXIT
(cd "$HP_WORK/upstream/cmix-neif-2.0" && tar cf - --exclude=./.git .) | tar xf - -C "$W/entry"
cat > "$W/run.sh" <<'EOS'
set -euo pipefail
W=$1; ENWIK9=$2
JOBS=4 bash $W/entry/training/tf/1_dump/build_dump_tools.sh $W/entry $W/tools bed
cd $W/bed
cp $W/entry/dictionary/english.dic .dict
cp $W/entry/src/readalike_prepr/data/new_article_order .new_article_order
/usr/bin/time -v $W/tools/cmix_bed -e $ENWIK9 out > enc.log 2>&1 || { tail -20 enc.log; exit 1; }
tail -25 enc.log
ls -la
sha256sum censpruef_strom.bin censpruef_kanon.bin censpruef_vs3.bin
EOS
apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B "$W" -B "$W/tmp:/tmp" --pwd "$W" \
  "$HP_SIF" bash "$W/run.sh" "$W" "$HP_ENWIK9"
RC=$?
if [ $RC -eq 0 ]; then
  cp "$W/bed/censpruef_strom.bin" "$W/bed/censpruef_kanon.bin" "$W/bed/censpruef_vs3.bin" "$OUT/" && echo "done $(date -u +%FT%TZ)" > "$OUT/DONE"
fi
exit $RC
