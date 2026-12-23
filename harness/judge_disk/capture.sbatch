#!/bin/bash
#SBATCH -J hp101-capture
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=15900M
#SBATCH -t 00:30:00
#SBATCH -o logs/%x-%j.out
# Slot 101: run the slot 80 candidate comp9 until the coder starts, then keep a copy of
# the coder stream (archive9.cmix.temp) and of .dict for the PPMd-only replay. Killed after the copy.
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
EXE=$HP_WORK/builds/80-rel-b80wfin-b5h/comp9
OUT=$HP_RUNS/101-judge-disk/stream; mkdir -p "$OUT"
WD="/scratch/local/hp101-$SLURM_JOB_ID"; mkdir -p "$WD/tmp"; cd "$WD"
cp "$EXE" ./comp9; chmod +x ./comp9; cp "$HP_ENWIK9" ./enwik9
apptainer exec --cleanenv --no-home -B /proj -B "$WD" -B "$WD/tmp:/tmp" --pwd "$WD" "$HP_SIF" ./comp9 > "$OUT/stdout.log" 2> "$OUT/stderr.log" &
PID=$!
T0=$(date +%s)
while kill -0 $PID 2>/dev/null; do
  sleep 5
  if grep -q 'progress 0.00' "$OUT/stderr.log" 2>/dev/null; then break; fi
done
echo "coding started after $(( $(date +%s) - T0 )) s"
ls -la "$WD" "$WD/tmp" > "$OUT/ls.txt"
sleep 20   # a little coding, so the temp file is certainly complete and in use
ls -la "$WD" >> "$OUT/ls.txt"
for f in "$WD"/*.cmix.temp "$WD"/.dict; do [ -e "$f" ] && cp "$f" "$OUT/"; done
kill $PID; sleep 2; pkill -u $USER -f "$WD/comp9" ; pkill -u $USER -f "./comp9"
sha256sum "$OUT"/* > "$OUT/SHA256SUMS" 2>/dev/null
ls -la "$OUT"
cd /; rm -rf "$WD"
