#!/bin/bash
#SBATCH -J hp-108-par
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=21500M
#SBATCH -t 02:25:00
#SBATCH -o logs/%x-%j.out
# Slot 108 (copy of slot 105's par.sbatch, 2 runs: ctl and arm twins): several L1 builds AT THE SAME TIME on one node, each pinned to the first hardware thread of its own
# physical core (the sibling threads stay idle), all to the same stop offset.  Same per-run files as slot 88's
# xover.sbatch (whose run_one this copies):
#   sbatch -A berzelius-2026-371 --export=ALL,TAG=108-floor/p1,SEQ="88-l1-cand=ctl 108-l1-f=F",STOP_BYTES=30064200 \
#     harness/slot105/par.sbatch
# Per run: $HP_RUNS/$TAG/<label>/{l1_progress.tsv,result.env,time.txt,stderr.log,stdout.log,rss.txt}
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${TAG:?}" "${SEQ:?}" "${STOP_BYTES:?}"
STOP="$STOP_BYTES"
read -r -a SL <<< "$SEQ"
for R in "${SL[@]}"; do
  [ -x "$HP_WORK/builds/${R%%=*}/comp9.unpacked" ] || { echo "no build ${R%%=*}" >&2; exit 2; }
done
ALLOC=$(taskset -cp $$ | sed 's/.*: //')
# one thread per physical core: expand the list, keep a thread whose core was not seen yet
CPUS=()
declare -A SEEN
for part in $(echo "$ALLOC" | tr ',' ' '); do
  if [[ $part == *-* ]]; then a=${part%-*}; b=${part#*-}; else a=$part; b=$part; fi
  for ((c=a; c<=b; c++)); do
    core=$(cat /sys/devices/system/cpu/cpu$c/topology/core_id)/$(cat /sys/devices/system/cpu/cpu$c/topology/physical_package_id)
    [ -n "${SEEN[$core]:-}" ] && continue
    SEEN[$core]=1; CPUS+=("$c")
  done
done
echo "allocation: $ALLOC; one thread per core: ${CPUS[*]}"
[ ${#CPUS[@]} -ge ${#SL[@]} ] || { echo "fewer cores (${#CPUS[@]}) than runs (${#SL[@]})" >&2; exit 2; }
OUTD="$HP_RUNS/$TAG"; mkdir -p "$OUTD"
{ echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "alloc=$ALLOC"; echo "cpus=${CPUS[*]}";
  for c in "${CPUS[@]}"; do echo "siblings_$c=$(cat /sys/devices/system/cpu/cpu$c/topology/thread_siblings_list)"; done
  echo "stop_bytes=$STOP"; echo "seq=$SEQ"; } > "$OUTD/job.env"
ROOT="/scratch/local/hp-108-$SLURM_JOB_ID"; mkdir -p "$ROOT"
cp "$HP_ENWIK9" "$ROOT/enwik9"
( while :; do
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$(cut -d' ' -f1-4 /proc/loadavg)" \
      "$(scontrol show node "$(hostname -s)" 2>/dev/null | sed -n 's/.*CPUAlloc=\([0-9]*\).*/\1/p')"
    sleep 120
  done ) >> "$OUTD/load.tsv" 2>/dev/null &
LOADPID=$!

run_one() {
  local B="${1%%=*}" LABEL="${1##*=}" CPU="$2"
  local BD="$HP_WORK/builds/$B" RES="$OUTD/$LABEL" WD="$ROOT/$LABEL"
  mkdir -p "$RES" "$WD/tmp"; cd "$WD"
  cp "$BD/comp9.unpacked" ./cmix; chmod +x ./cmix
  ln -f "$ROOT/enwik9" ./enwik9 2>/dev/null || cp "$ROOT/enwik9" ./enwik9
  rm -f "$RES/l1_progress.tsv"
  {
    echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "build=$B"; echo "kind=unpacked"; echo "exe=$BD/comp9.unpacked"
    echo "exe_sha256=$(sha256sum "$BD/comp9.unpacked" | cut -d' ' -f1)"
    echo "build_defines=$(sed -n 's/^defines=//p' "$BD/build.env" 2>/dev/null)"
    echo "comp9_bytes=$(sed -n 's/^comp9_bytes=//p' "$BD/build.env" 2>/dev/null)"
    echo "cpu_model=$(lscpu | sed -n 's/^Model name: *//p')"; echo "pinned_cpu=$CPU"
    echo "stop_bytes=$STOP"; echo "start=$(date -u +%FT%TZ)"
  } > "$RES/result.env"
  local T0; T0=$(date +%s)
  taskset -c "$CPU" /usr/bin/time -v -o "$RES/time.txt" \
    apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 \
      --env L1_LOG="$RES/l1_progress.tsv" --env L1_STOP="$STOP" \
      -B /proj -B "$WD" -B "$WD/tmp:/tmp" --pwd "$WD" "$HP_SIF" \
      env PATH="$WD:/usr/local/bin:/usr/bin:/bin" ./cmix \
      > "$RES/stdout.log" 2> "$RES/stderr.log" &
  local PID=$!
  "$HP_REPO/harness/bin/rss_sampler.sh" "$PID" "$RES/rss.txt" 5 &
  wait "$PID"; local RC=$?
  local T1; T1=$(date +%s)
  {
    echo "end=$(date -u +%FT%TZ)"; echo "exit_code=$RC"; echo "wall_s=$((T1-T0))"
    echo "peak_tree_rss_kb=$(cut -d' ' -f2 "$RES/rss.txt" 2>/dev/null)"
    echo "last_checkpoint=$(grep -v '^#' "$RES/l1_progress.tsv" 2>/dev/null | tail -1 | tr '\t' ' ')"
  } >> "$RES/result.env"
  cd /; rm -rf "$WD"
  return $RC
}

PIDS=()
i=0
for R in "${SL[@]}"; do
  echo "$(date -u +%FT%TZ) start $R on cpu ${CPUS[$i]}"
  run_one "$R" "${CPUS[$i]}" &
  PIDS+=($!); i=$((i+1))
done
for p in "${PIDS[@]}"; do wait "$p" || echo "a run exited $?"; done
kill "$LOADPID" 2>/dev/null
for R in "${SL[@]}"; do echo "== $R"; cat "$OUTD/${R##*=}/result.env"; done
rm -rf "$ROOT"
