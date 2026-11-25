#!/bin/bash
# Slot 42: every 10 min, per arm of job $1: stream position (last L1 checkpoint), PPMd pool (size of the
# /memfd:ppmd_page frame mapping, MiB), VmRSS of the coder (kB).  Run inside the job: srun --overlap.
J=$1; R=$2; shift 2
while pgrep -x cmix >/dev/null; do
  for p in $(pgrep -x cmix); do
    cwd=$(readlink /proc/$p/cwd); case "$cwd" in */hp-l1-$J/*) ;; *) continue;; esac
    a=${cwd##*/}
    pool=$(awk '/memfd:ppmd_page/ {split($1,x,"-"); s+=strtonum("0x" x[2]) - strtonum("0x" x[1])} END{printf "%.0f", s/1048576}' /proc/$p/maps)
    rss=$(awk '/VmRSS/{print $2}' /proc/$p/status)
    pos=$(grep -v '^#' $R/$a/l1_progress.tsv 2>/dev/null | tail -1 | cut -f1)
    echo -e "$(date +%s)\t$pos\t$pool\t$rss" >> $R/$a/pool.tsv
  done
  sleep 600
done
