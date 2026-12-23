#!/bin/bash
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Slot 101: one arm of the PPMd-only replay (see replay.cpp). The cgroup size is the sbatch --mem.
#   sbatch -A berzelius-2026-371 -J hp101-<tag> --mem=16384M --export=ALL,TAG=<tag>,SCHED=cand|leader[,SLEEP_US=1000][,STOP=bytes][,END_MIB=512] replay.sbatch
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${TAG:?}" "${SCHED:?}"
R=$HP_RUNS/101-judge-disk; OUT=$R/arms/$TAG; mkdir -p "$OUT"
RD="/scratch/local/hp101r-$SLURM_JOB_ID"; mkdir -p "$RD/tmp"; cd "$RD"; cp "$R/stream/dict" .dict
CG=$(awk -F: '$2=="memory"{print $3}' /proc/self/cgroup)
{ echo "job=$SLURM_JOB_ID node=$(hostname) tag=$TAG sched=$SCHED sleep_us=${SLEEP_US:-0} stop=${STOP:-0} end_mib=${END_MIB:-512}"
  echo "cgroup=$CG limit=$(cat /sys/fs/cgroup/memory$CG/memory.limit_in_bytes 2>/dev/null) memsw=$(cat /sys/fs/cgroup/memory$CG/memory.memsw.limit_in_bytes 2>/dev/null)"
  df -h /scratch/local | tail -1; cat /proc/sys/vm/dirty_ratio /proc/sys/vm/dirty_background_ratio /proc/sys/vm/dirty_bytes 2>/dev/null | tr '\n' ' '; echo
  cat /sys/block/nvme0n1/queue/read_ahead_kb 2>/dev/null; } > "$OUT/env.txt"
( while true; do echo "$(date +%s) $(grep -E '^(total_cache|total_rss|total_dirty|total_writeback|total_inactive_file|total_active_file) ' /sys/fs/cgroup/memory$CG/memory.stat 2>/dev/null | tr '\n' ' ')"; sleep 30; done > "$OUT/memstat.txt" ) &
MS=$!
CPU=$(taskset -cp $$ | sed 's/.*: //' | tr ',' '\n' | head -1 | cut -d- -f1)
export APPTAINERENV_RP_STREAM=$R/stream/archive9.cmix.temp APPTAINERENV_RP_STOP=${STOP:-0} APPTAINERENV_RP_SCHED=$SCHED \
  APPTAINERENV_RP_RSS_KIB=${RSS_KIB:-10240000} APPTAINERENV_RP_META_POS=3743139 APPTAINERENV_RP_ZEILE_POS=13023914 \
  APPTAINERENV_RP_WARM_POS=13514276 APPTAINERENV_RP_REPORT_MB=8 APPTAINERENV_RP_SLEEP_US=${SLEEP_US:-0} \
  APPTAINERENV_RP_END_MIB=${END_MIB:-512}
taskset -c "$CPU" /usr/bin/time -v -o "$OUT/time.txt" apptainer exec --cleanenv --no-home -B /proj -B "$RD" -B "$RD/tmp:/tmp" \
  --pwd "$RD" "$HP_SIF" "$R/bin/replay" > "$OUT/replay.log" 2> "$OUT/stderr.log"
echo "exit=$?" >> "$OUT/env.txt"
kill $MS
cd /; rm -rf "$RD"
