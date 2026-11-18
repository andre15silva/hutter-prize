#!/bin/bash
# rss_sampler.sh ROOT_PID OUTFILE [INTERVAL_S]
# Samples the summed resident set size (kB) of ROOT_PID and all its descendants
# and keeps the peak in OUTFILE ("peak_rss_kb <n>"), plus a coarse time series in
# OUTFILE.series. This mirrors how the Hutter Prize Judging Assistant counts
# memory (whole process tree), unlike time(1), which reports one process.
root="$1"; out="$2"; iv="${3:-5}"; peak=0; n=0
while kill -0 "$root" 2>/dev/null; do
  cur=$(ps -e -o pid=,ppid=,rss= | awk -v r="$root" '
    { pp[$1]=$2; rss[$1]=$3 }
    END { for (p in pp) { q=p; d=0; while (q!=r && q in pp && d<64) { q=pp[q]; d++ } if (q==r) s+=rss[p] } print s+0 }')
  [ "$cur" -gt "$peak" ] && peak=$cur && echo "peak_rss_kb $peak" > "$out"
  n=$((n+1)); [ $((n % 120)) -eq 1 ] && echo "$(date +%s) $cur" >> "$out.series"
  sleep "$iv"
done
