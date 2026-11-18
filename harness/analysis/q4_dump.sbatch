#!/bin/bash
#SBATCH -J hp03-dump
#SBATCH -p berzelius-cpu
#SBATCH -c 2
#SBATCH -t 08:00:00
# Q4: the "dump run" of training/tf/1_dump/README.md section 2 of cmix-neif-2.0 on the full bed
# (unmodified upstream source + trainmodes.patch, TRAIN_MODE 2, no transformer, no priors):
# writes the fed rows of the transformer (stream rows and inserted rows, 12-byte records with
# document-start / inserted flags), the zone mask and the match channel.  Needs the bed run
# (q4_bed.sbatch).  Outputs are copied to $HP_WORK/runs/03-anatomy/dump/ (about 8 GB).
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
BED=$HP_WORK/runs/03-anatomy/bed
OUT=$HP_WORK/runs/03-anatomy/dump; mkdir -p "$OUT"
[ -f "$BED/DONE" ] || { echo "no bed run in $BED"; exit 1; }
W=/scratch/local/hp03-$SLURM_JOB_ID; mkdir -p "$W/entry" "$W/tools" "$W/dump" "$W/tmp"
trap 'rm -rf "$W"' EXIT
(cd "$HP_WORK/upstream/cmix-neif-2.0" && tar cf - --exclude=./.git .) | tar xf - -C "$W/entry"
cp "$BED/censpruef_kanon.bin" "$BED/censpruef_vs3.bin" "$W/"
cat > "$W/run.sh" <<'EOS'
set -euo pipefail
W=$1
JOBS=2 bash $W/entry/training/tf/1_dump/build_dump_tools.sh $W/entry $W/tools dump
cd $W/dump
cp $W/entry/dictionary/english.dic .dict
cp $W/censpruef_vs3.bin .vs3
ln -sf /dev/null aus
export OMP_NUM_THREADS=1 NEIF_TF1_WEIGHTS=no-container-in-this-mode NEIF_TF1_PAKET_DUMP=./ \
       NEIF_TF1_GATE_DUMP=$W/dump/zonenmaske.u8 NEIF_TF1_MATCH_DUMP=./ NEIF_TF1_SAVE_PRIORS=/dev/null
/usr/bin/time -v $W/tools/cmix_dump -n $W/censpruef_kanon.bin ./aus > stderr.txt 2>&1 || { tail -30 stderr.txt; exit 1; }
tail -30 stderr.txt
rm -f aus.cmix.temp ppm.page
ls -la
EOS
apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B "$W" -B "$W/tmp:/tmp" --pwd "$W" \
  "$HP_SIF" bash "$W/run.sh" "$W"
RC=$?
if [ $RC -eq 0 ]; then
  cp "$W/dump/paket-zeilen.bin" "$W/dump/zonenmaske.u8" "$W/dump/stderr.txt" "$OUT/" && echo "done $(date -u +%FT%TZ)" > "$OUT/DONE"
  [ -f "$W/dump/progress.log" ] && cp "$W/dump/progress.log" "$OUT/"
fi
exit $RC
