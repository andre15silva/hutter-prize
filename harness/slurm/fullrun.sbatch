#!/bin/bash
#SBATCH -J hp-fullrun
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 3-00:00:00
#SBATCH -o logs/%x-%j.out
# Full-length, rule-faithful run of one Hutter Prize program on enwik9:
# one pinned core, node-local NVMe working directory, whole-tree peak RSS.
#
#   sbatch -A $HP_ACCOUNT --export=ALL,MODE=compress,EXE=/path/comp9,TAG=name     harness/slurm/fullrun.sbatch
#   sbatch -A $HP_ACCOUNT --export=ALL,MODE=decompress,EXE=/path/archive9,TAG=name harness/slurm/fullrun.sbatch
#
# compress:   runs "./comp9 $ARGS" next to enwik9, expects $ARCHIVE_NAME (default archive9)
# decompress: runs "./archive9" in an empty directory, expects $OUT_NAME (default enwik9_uncompressed)
# Results land in $HP_RUNS/$TAG/ (result.env, progress.log, time.txt, and the archive for compress).
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${MODE:?}" "${EXE:?}" "${TAG:?}"
ARGS="${ARGS:-}"; ARCHIVE_NAME="${ARCHIVE_NAME:-archive9}"; OUT_NAME="${OUT_NAME:-enwik9_uncompressed}"
RES="$HP_RUNS/$TAG"; mkdir -p "$RES"
WD="/scratch/local/hp-$SLURM_JOB_ID"; mkdir -p "$WD/tmp"; cd "$WD"
CPU=$(taskset -cp $$ | sed 's/.*: //' | tr ',' '\n' | head -1 | cut -d- -f1)
{
  echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "mode=$MODE"; echo "exe=$EXE"
  echo "exe_sha256=$(sha256sum "$EXE" | cut -d' ' -f1)"; echo "exe_bytes=$(stat -c %s "$EXE")"
  echo "cpu_model=$(lscpu | sed -n 's/^Model name: *//p')"; echo "pinned_cpu=$CPU"
  echo "start=$(date -u +%FT%TZ)"
} > "$RES/result.env"
if [ "$MODE" = compress ]; then
  cp "$EXE" ./comp9; chmod +x ./comp9; cp "$HP_ENWIK9" ./enwik9; CMD="./comp9 $ARGS"; WATCH="$ARCHIVE_NAME"
else
  cp "$EXE" ./archive9; chmod +x ./archive9; CMD="./archive9"; WATCH="$OUT_NAME"
fi
df -h /scratch/local | tail -1
# progress heartbeat: output size and directory listing every 10 minutes
( while true; do sleep 600; echo "$(date -u +%FT%TZ) $(stat -c %s "$WATCH" 2>/dev/null || echo 0) $(du -s --block-size=1M . | cut -f1)MiB"; done >> "$RES/progress.log" ) &
HB=$!
T0=$(date +%s)
# /tmp inside the container is bound to node-local disk: the programs put large tmpfile()s there.
taskset -c "$CPU" /usr/bin/time -v -o "$RES/time.txt" \
  apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B "$WD" -B "$WD/tmp:/tmp" --pwd "$WD" "$HP_SIF" $CMD > "$RES/stdout.log" 2> "$RES/stderr.log" &
PID=$!
"$HP_REPO/harness/bin/rss_sampler.sh" "$PID" "$RES/rss.txt" 5 &
wait "$PID"; RC=$?
T1=$(date +%s); kill "$HB" 2>/dev/null
{
  echo "end=$(date -u +%FT%TZ)"; echo "exit_code=$RC"; echo "wall_s=$((T1-T0))"
  echo "wall_h=$(awk -v s=$((T1-T0)) 'BEGIN{printf "%.2f", s/3600}')"
  echo "user_s=$(sed -n 's/.*User time (seconds): //p' "$RES/time.txt")"
  echo "sys_s=$(sed -n 's/.*System time (seconds): //p' "$RES/time.txt")"
  echo "peak_tree_rss_kb=$(cut -d' ' -f2 "$RES/rss.txt" 2>/dev/null)"
  echo "peak_proc_rss_kb=$(sed -n 's/.*Maximum resident set size (kbytes): //p' "$RES/time.txt")"
} >> "$RES/result.env"
ls -la "$WD" > "$RES/ls.txt"
if [ "$MODE" = compress ]; then
  if [ -s "$ARCHIVE_NAME" ]; then
    echo "archive_bytes=$(stat -c %s "$ARCHIVE_NAME")" >> "$RES/result.env"
    echo "archive_sha256=$(sha256sum "$ARCHIVE_NAME" | cut -d' ' -f1)" >> "$RES/result.env"
    echo "S_bytes=$(( $(stat -c %s "$ARCHIVE_NAME") + $(stat -c %s "$EXE") + ${#ARGS} ))" >> "$RES/result.env"
    cp "$ARCHIVE_NAME" "$RES/$ARCHIVE_NAME"
  else echo "archive_bytes=MISSING" >> "$RES/result.env"; fi
else
  if [ -s "$OUT_NAME" ]; then
    H=$(sha256sum "$OUT_NAME" | cut -d' ' -f1)
    echo "out_bytes=$(stat -c %s "$OUT_NAME")" >> "$RES/result.env"; echo "out_sha256=$H" >> "$RES/result.env"
    [ "$H" = "$HP_ENWIK9_SHA256" ] && echo "roundtrip=OK" >> "$RES/result.env" || echo "roundtrip=MISMATCH" >> "$RES/result.env"
  else echo "roundtrip=NO_OUTPUT" >> "$RES/result.env"; fi
fi
cat "$RES/result.env"
cd /; rm -rf "$WD"
