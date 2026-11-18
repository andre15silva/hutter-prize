#!/bin/bash
#SBATCH -J hp-l1report02
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
# Slot 02: evaluate the 10 % L1 runs once they have ended (submit with
# --dependency=afterany:<run jobs>).  Runs a FROZEN copy of the harness tools
# (BIN, copied at submission time) so that later edits cannot reach it.
#
#   OUT=$HP_RUNS/02-report; mkdir -p $OUT/bin; cp harness/bin/*.py $OUT/bin/
#   cp compressor/doc/stream_rate.tsv $OUT/
#   sbatch -A $HP_ACCOUNT --dependency=afterany:J1:J2... \
#     --export=ALL,OUT=$OUT harness/slurm/l1report02.sbatch
#
# Writes $OUT/{accept.txt, compare_*.txt, prof10.txt, prof10.tsv, prof5.txt,
# prof5.tsv, ledger_*.txt}.
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
: "${OUT:?}"
BIN="$OUT/bin"; REF="$OUT/stream_rate.tsv"; R="$HP_RUNS"
PY="apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj $HP_SIF python3"

# D1: every control and variant against the published stream_rate.tsv
for d in "$R"/02-*/*/; do
  [ -s "$d/l1_progress.tsv" ] || continue
  echo "== $d $(grep -h '^build_defines=\|^job=' "$d/result.env" | tr '\n' ' ')"
  python3 "$BIN/l1_compare.py" --ref "$REF" "$d" | grep '^\[ref\]'
done > "$OUT/accept.txt" 2>&1

# D3: byte/time tables of every ablation job
for j in sem tau fwbitl fxcm; do
  python3 "$BIN/l1_compare.py" "$R/02-abl10-$j/ctl" "$R"/02-abl10-$j/02-* --zones \
    --at 1,2,2.6,3,3.8,5,6,7,8,9,10 > "$OUT/compare_$j.txt" 2>&1
done

# D2: profiles (5 % run with cycles+instructions; 10 % run, cycles only)
$PY "$BIN/l1_profile.py" "$R/02-prof5/02-l1v2" "$HP_WORK/builds/02-l1v2/cmix.debug" --project --detail 25 \
  --tsv "$OUT/prof5.tsv" > "$OUT/prof5.txt" 2>&1
if [ -s "$R/02-base10-perf/02-l1/perf_hist.tsv.gz" ]; then
  $PY "$BIN/l1_profile.py" "$R/02-base10-perf/02-l1" "$HP_WORK/builds/02-l1/cmix.debug" --project --detail 25 \
    --ranges "metadata block:0-3.74,census metadata block:3.74-13.024,text start:13.024-15.282,redirect block:15.282-18.93,articles 19-30 MB:18.93-30,articles 30-40 MB:30-40,articles 40-49.6 MB:40-49.61" \
    --tsv "$OUT/prof10_ranges.tsv" > "$OUT/prof10_ranges.txt" 2>&1
  $PY "$BIN/l1_profile.py" "$R/02-base10-perf/02-l1" "$HP_WORK/builds/02-l1/cmix.debug" --project --detail 25 \
    --tsv "$OUT/prof10.tsv" > "$OUT/prof10.txt" 2>&1
fi
PROF="$OUT/prof5.tsv"
[ -s "$OUT/prof10.tsv" ] && PROF="$OUT/prof10.tsv"

# the profile of the 10 % run has cycles only; the IPC ratios need instructions: use the 5 % one
M="layer-0 mixers+final mixer + SSE+BITLSTM+adaptive depth"
L() { python3 "$BIN/l1_ledger.py" --ref "$REF" --profile "$OUT/prof5.tsv" "$@"; }
L "$R/02-abl10-sem/ctl" "$R/02-abl10-sem/02-nosem@SEMCACHE+end stages" \
  "$R/02-abl10-sem/02-semq95@SEMCACHE+end stages" > "$OUT/ledger_sem.txt" 2>&1
L "$R/02-abl10-tau/ctl" "$R/02-abl10-tau/02-tau6@$M" "$R/02-abl10-tau/02-tau5@$M" > "$OUT/ledger_tau.txt" 2>&1
L "$R/02-abl10-fwbitl/ctl" "$R/02-abl10-fwbitl/02-nofw@fast-weight head" \
  "$R/02-abl10-fwbitl/02-nobitl@BITLSTM" > "$OUT/ledger_fwbitl.txt" 2>&1
L "$R/02-abl10-fxcm/ctl" "$R/02-abl10-fxcm/02-fxn1@layer-0 mixers" \
  "$R/02-abl10-fxcm/02-fxn2@layer-0 mixers" > "$OUT/ledger_fxcm.txt" 2>&1
echo "done $(date -u +%FT%TZ)" > "$OUT/DONE"
