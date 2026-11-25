#!/bin/bash
#SBATCH -J hp-49-l1run
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 12:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/49-gln-sparse/logs/%x-%j.out
# Slot 49 copy (from slot 47) of harness/slurm/l1run.sbatch: one build, several GLN49 arms.
#   ARMFILE   lines "label<TAB>GLN49 string" (empty string = baseline rule); every arm
#             runs BUILD on its own pinned core; "@RES@" in the string = the arm's result dir.
#   BUILD     build name under $HP_WORK/builds
# L1 verifier: partial, exact runs of one or more compressor builds on enwik9.
# Every build runs on its own pinned physical core, in its own node-local
# directory, and stops cleanly once STOP stream bytes are coded.  A build must
# have been made with -DL1_HARNESS=1 (harness/bin/l1_build.sh), otherwise it
# writes no checkpoint log and does not stop.
#
#   sbatch -A $HP_ACCOUNT -c <2 x number of builds, at least 4> -t <hh:mm:ss> \
#     --export=ALL,TAG=02-accept,BUILDS="02-l1",STOP_PCT=10 harness/slurm/l1run.sbatch
#
#   BUILDS     build names under $HP_WORK/builds, separated by blanks; "build=label"
#              names the result directory (default: the build name), so one
#              build can run twice.  Running a control build in the same job as
#              the variants gives timings taken under the same node load.
#   STOP_PCT   stop at this percentage of the BASELINE stream (501,062,281 B),
#              rounded down to a multiple of the 0.1 % window (501,070 B); or
#   STOP_BYTES stop at exactly this stream offset.  Neither: run to the end.
#   KIND       unpacked (default): builds/<b>/comp9.unpacked, starts at once,
#              can be profiled.  packed: builds/<b>/comp9 as it would be
#              submitted (3 x 50 s of unpacking first; same coder).
#   PERF       1: sample user-space cycles and instructions with perf (each at
#              PERF_HZ, default 499 Hz; PERF_EVENTS) and reduce them on the node
#              to a histogram per 0.1 % window and instruction address
#              (perf_hist.tsv.gz, read by harness/bin/l1_profile.py).
#              0 (default): no sampling.
#   PERF_STAT  1: also count cycles/instructions every 30 s with perf stat
#              (perf_stat.csv).  Default 0: the v2 log carries both counters
#              per checkpoint.
#   L1_STEP    passed to the program (see compressor/src/l1_harness.h)
#   Memory: the tables are touched within the first 20 minutes, so every run
#   needs about 10.3 GB whatever its length; a core brings 7.95 GB, hence two
#   cores per run.
#
# Results: $HP_RUNS/$TAG/<label>/{l1_progress.tsv,result.env,time.txt,stderr.log,
#          stdout.log,rss.txt,perf_stat.csv,perf_hist.tsv.gz}
# Compare runs with harness/bin/l1_compare.py, profile with harness/bin/l1_profile.py.
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${TAG:?}" "${BUILD:?}" "${ARMFILE:?}"
BUILDS=$(cut -f1 "$ARMFILE" | sed "s|^|$BUILD=|" | tr '\n' ' ')
HARNESS="${HARNESS:-$HP_REPO/harness}"
KIND="${KIND:-unpacked}"; PERF="${PERF:-0}"; PERF_STAT="${PERF_STAT:-0}"; PERF_HZ="${PERF_HZ:-499}"
PERF_EVENTS="${PERF_EVENTS:-cycles:u,instructions:u}"
BASE_STREAM=501062281; WIN=501070
STOP=""
if [ -n "${STOP_BYTES:-}" ]; then STOP="$STOP_BYTES"
elif [ -n "${STOP_PCT:-}" ]; then
  STOP=$(awk -v p="$STOP_PCT" -v n=$BASE_STREAM -v w=$WIN 'BEGIN{printf "%d", int(p/100*n/w + 1e-9)*w}')
fi
# one hardware thread on each distinct physical core of the allocation
mapfile -t CPUS < <(for c in $(taskset -cp $$ | sed 's/.*: //' | tr ',' '\n' | while IFS=- read a b; do seq "$a" "${b:-$a}"; done); do
  echo "$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id):$(cat /sys/devices/system/cpu/cpu$c/topology/core_id) $c"
done | sort -k1,1 -u | awk '{print $2}' | sort -n)
echo "allocation: $(taskset -cp $$); one thread per core: ${CPUS[*]}"
read -r -a BL <<< "$BUILDS"
[ "${#BL[@]}" -le "${#CPUS[@]}" ] || { echo "more builds (${#BL[@]}) than cores (${#CPUS[@]})" >&2; exit 2; }
ROOT="/scratch/local/hp-l1-$SLURM_JOB_ID"; mkdir -p "$ROOT"
df -h /scratch/local | tail -1

run_one() {
  local B="${1%%=*}" LABEL="${1##*=}" CPU="$2"
  local FWS; FWS=$(awk -F'\t' -v l="$LABEL" '$1==l{print $2}' "$ARMFILE")
  FWS="${FWS//@RES@/$HP_RUNS/$TAG/$LABEL}"
  local BD="$HP_WORK/builds/$B" RES="$HP_RUNS/$TAG/$LABEL" WD="$ROOT/$LABEL"
  mkdir -p "$RES" "$WD/tmp"; cd "$WD"
  local EXE CMD
  if [ "$KIND" = packed ]; then
    EXE="$BD/comp9"; cp "$EXE" ./comp9; chmod +x ./comp9; CMD="./comp9"
  else
    # The unpacked image finds its appended blocks under the name ./cmix and
    # starts itself through the shell for the two embedded blocks.
    EXE="$BD/comp9.unpacked"; cp "$EXE" ./cmix; chmod +x ./cmix
    CMD="env PATH=$WD:/usr/local/bin:/usr/bin:/bin ./cmix"
  fi
  cp "$HP_ENWIK9" ./enwik9
  rm -f "$RES/l1_progress.tsv"
  {
    echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "build=$B"; echo "kind=$KIND"; echo "exe=$EXE"
    echo "exe_sha256=$(sha256sum "$EXE" | cut -d' ' -f1)"
    echo "build_defines=$(sed -n 's/^defines=//p' "$BD/build.env" 2>/dev/null)"
    echo "cpu_model=$(lscpu | sed -n 's/^Model name: *//p')"; echo "pinned_cpu=$CPU"
    echo "stop_bytes=${STOP:-none}"; echo "perf=$PERF"; echo "perf_hz=$PERF_HZ"
    echo "runs_in_job=${#BL[@]}"; echo "gln49=$FWS"; echo "start=$(date -u +%FT%TZ)"
  } > "$RES/result.env"
  local WRAP=()
  [ "$PERF_STAT" = 1 ] && WRAP+=(perf stat -x, -I 30000 -e cycles:u,instructions:u -o "$RES/perf_stat.csv" --)
  [ "$PERF" = 1 ] && WRAP+=(perf record -q -k CLOCK_MONOTONIC -e "$PERF_EVENTS" -F "$PERF_HZ" -o "$WD/perf.data" --)
  local T0; T0=$(date +%s)
  taskset -c "$CPU" /usr/bin/time -v -o "$RES/time.txt" "${WRAP[@]}" \
    apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 \
      --env L1_LOG="$RES/l1_progress.tsv" --env L1_DUMP_PATH="$RES/l1_dump.bin" ${L1_SHUF_B:+--env L1_SHUF_B="$L1_SHUF_B"} ${L1_ORDER_IN:+--env L1_ORDER_IN="$L1_ORDER_IN"} ${L1_ORDER_OUT:+--env L1_ORDER_OUT="$L1_ORDER_OUT"} ${L1_SHUF_N:+--env L1_SHUF_N="$L1_SHUF_N"} ${L1_SHUF_SEED:+--env L1_SHUF_SEED="$L1_SHUF_SEED"} ${STOP:+--env L1_STOP="$STOP"} \
      ${L1_STEP:+--env L1_STEP="$L1_STEP"} ${FWS:+--env GLN49="$FWS"} \
      -B /proj -B "$WD" -B "$WD/tmp:/tmp" --pwd "$WD" "$HP_SIF" $CMD \
      > "$RES/stdout.log" 2> "$RES/stderr.log" &
  local PID=$!
  "$HP_REPO/harness/bin/rss_sampler.sh" "$PID" "$RES/rss.txt" 5 &
  wait "$PID"; local RC=$?
  local T1; T1=$(date +%s)
  {
    echo "end=$(date -u +%FT%TZ)"; echo "exit_code=$RC"; echo "wall_s=$((T1-T0))"
    # CPU seconds of the coder alone, from its own log (time(1) does not see
    # through the container starter): cpu, user, sys since Compress() started
    echo "coder_cpu_user_sys_s=$(grep -v '^#' "$RES/l1_progress.tsv" 2>/dev/null | tail -1 | awk -F'\t' '{print $3, $7, $8}')"
    echo "peak_tree_rss_kb=$(cut -d' ' -f2 "$RES/rss.txt" 2>/dev/null)"
    echo "last_checkpoint=$(grep -v '^#' "$RES/l1_progress.tsv" 2>/dev/null | tail -1 | tr '\t' ' ')"
    echo "scratch_mib=$(du -s --block-size=1M "$WD" | cut -f1)"
  } >> "$RES/result.env"
  if [ "$PERF" = 1 ] && [ -s "$WD/perf.data" ]; then
    echo "perf_data_bytes=$(stat -c %s "$WD/perf.data")" >> "$RES/result.env"
    # reduce on the node: (0.1 % window, address or dso) -> samples, period
    perf script -i "$WD/perf.data" -F comm,time,event,ip,period,dso 2> "$RES/perf_script.err" \
      | python3 "$HARNESS/bin/l1_perf_reduce.py" "$RES/l1_progress.tsv" "$WD/cmix" \
      | gzip > "$RES/perf_hist.tsv.gz"
    echo "perf_hist_bytes=$(stat -c %s "$RES/perf_hist.tsv.gz")" >> "$RES/result.env"
  fi
  ls -la "$WD" > "$RES/ls.txt"
  cd /; rm -rf "$WD"
}

i=0
for B in "${BL[@]}"; do
  [ -x "$HP_WORK/builds/${B%%=*}/comp9" ] || { echo "no build ${B%%=*}" >&2; exit 2; }
  run_one "$B" "${CPUS[$i]}" &
  i=$((i+1))
done
wait
for B in "${BL[@]}"; do echo "== $B"; cat "$HP_RUNS/$TAG/${B##*=}/result.env"; done
rm -rf "$ROOT"
