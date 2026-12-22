#!/bin/bash
#SBATCH -J hp-97-arcpfx
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 01:40:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/97-crumbs/logs/%x-%j.out
# Slot 97: prefix check of a REAL self-extracting archive9 (the shipped decompressor, packed, reading its weight
# container from the archive): start it without arguments, stop it after MINUTES, and compare the decoded coder
# stream it has written so far with the encoder's coder input (ref_prefix.bin of an ltrun enc run).
#   sbatch -A $HP_ACCOUNT --export=ALL,ARCHIVE=<archive9>,REF=<ref_prefix.bin>,OUTDIR=<dir>,MINUTES=75 archive_prefix.sbatch
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
: "${ARCHIVE:?}" "${REF:?}" "${OUTDIR:?}"; MINUTES=${MINUTES:-75}
mkdir -p "$OUTDIR"
WD=/scratch/local/hp-97-arc-$SLURM_JOB_ID; mkdir -p "$WD/tmp"; cd "$WD"
cp "$ARCHIVE" ./archive9; chmod +x ./archive9
{ echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "archive=$ARCHIVE"; echo "archive_bytes=$(stat -c %s archive9)";
  echo "archive_sha256=$(sha256sum archive9 | cut -d' ' -f1)"; echo "ref=$REF"; echo "minutes=$MINUTES"; } > "$OUTDIR/result.env"
timeout --signal=KILL $((MINUTES * 60)) apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B "$WD" \
  -B "$WD/tmp:/tmp" --pwd "$WD" "$HP_SIF" ./archive9 > "$OUTDIR/stdout.log" 2> "$OUTDIR/stderr.log"
echo "exit_code=$?" >> "$OUTDIR/result.env"
ls -la "$WD" > "$OUTDIR/ls.txt"
best=""; bestn=0
for f in "$WD"/.* "$WD"/*; do
  [ -f "$f" ] || continue
  case "$(basename "$f")" in archive9|.|..) continue;; esac
  n=$(stat -c %s "$f"); [ "$n" -gt 0 ] || continue
  # bytes of f that agree with the reference from the start
  same=$(cmp "$f" "$REF" 2>/dev/null | head -1)
  if [ -z "$same" ]; then m=$n; [ "$(stat -c %s "$REF")" -lt "$m" ] && m=$(stat -c %s "$REF"); else
    m=$(echo "$same" | sed -n 's/.*byte \([0-9]*\).*/\1/p'); m=$((m - 1)); fi
  echo "file $(basename "$f") bytes=$n agrees_with_ref_prefix=$m" >> "$OUTDIR/result.env"
  if [ "$m" -gt "$bestn" ]; then bestn=$m; best=$(basename "$f"); fi
done
{ echo "decoded_prefix_file=$best"; echo "decoded_prefix_bytes_equal_to_ref=$bestn"; } >> "$OUTDIR/result.env"
cat "$OUTDIR/result.env"
cd /; rm -rf "$WD"
