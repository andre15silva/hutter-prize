#!/bin/bash
#SBATCH -J hp03-screen
#SBATCH -p berzelius-cpu
#SBATCH -c 10
#SBATCH -t 02:00:00
# CPU screen of the candidate containers with harness/analysis/stream_ce.cpp (2.0 engine, fixed
# order-0 prior instead of the PPMd distribution, no match channel, no inserted rows): relative
# comparison of weight sets on identical input, NOT the coder's cross-entropy.
# Needs q2_tools.sbatch (binaries), q4_bed.sbatch (stream) and q3_candidates.py (MANIFEST.tsv).
#   sbatch q3_cpu_screen.sbatch [n_docs] [max_len]
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
A=$HP_WORK/wt/03-anatomy/harness/analysis
R=$HP_WORK/runs/03-anatomy
C=$HP_WORK/runs/03-candidates
S=$R/bed/censpruef_strom.bin
PY=$HP_WORK/venvs/train-env/.venv/bin/python
NDOCS=${1:-300}; MAXLEN=${2:-4096}
DL=$C/screen_doclist_${NDOCS}x${MAXLEN}.txt
OUT=$C/cpu_screen_${NDOCS}x${MAXLEN}.txt
$PY -I $A/make_doclist.py $S $DL $NDOCS $MAXLEN 1
: > $OUT.tmp
run() { apptainer exec --cleanenv --no-home -B /proj "$HP_SIF" "$@"; }
export -f run; export HP_SIF R S DL
# every candidate of the manifest, 2.0 engine
tail -n +2 $C/MANIFEST.tsv | cut -f1,6 | while IFS=$'\t' read -r id path; do echo "$id $path"; done > $C/.screen_jobs
xargs -P 8 -L 1 bash -c 'id=$0; p=$1; o=$(run $R/q2/bin/stream_ce_20 $p $S $DL 2>&1 | tail -1); echo "$id engine=2.0 $o"' < $C/.screen_jobs >> $OUT.tmp &
# cross-checks: the shipped containers with their own engines, and the cross-document prefix
( o=$(run $R/q2/bin/stream_ce_20 $HP_WORK/upstream/cmix-neif-2.0/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 $S $DL 2>&1 | tail -1); echo "shipped-2.0 engine=2.0 $o" >> $OUT.tmp ) &
( o=$(run $R/q2/bin/stream_ce_31 $HP_WORK/upstream/cmix-neif-3.1/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 $S $DL 2>&1 | tail -1); echo "shipped-3.1 engine=3.1 $o" >> $OUT.tmp ) &
wait
for pre in 256 2048; do
  ( o=$(run $R/q2/bin/stream_ce_20 $HP_WORK/upstream/cmix-neif-2.0/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 $S $DL $pre 2>&1 | tail -1); echo "shipped-2.0-prefix$pre engine=2.0 $o" >> $OUT.tmp ) &
done
wait
sort $OUT.tmp > $OUT; rm -f $OUT.tmp $C/.screen_jobs
cat $OUT
