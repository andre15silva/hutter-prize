#!/bin/bash
#SBATCH -J hp11-trace
#SBATCH -p berzelius-cpu
#SBATCH -c 2
#SBATCH -t 10:00:00
# Slot 11, final-stage nets: BITLSTM input trace (upstream training/tf/1_dump TRAIN_MODE 5, cmix_trace) on a prefix,
# with a 128-wide sketch of the transformer state (CMIX_BITL_TRACE_AUX_PROJ=128; its first 32 columns are the
# shipped 32-wide sketch, same Rng stream).  Stops once NREC records are written.
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
NREC=${1:-95000000}
OUT=$HP_WORK/runs/11/trace; mkdir -p $OUT
W=/scratch/local/hp11t-$SLURM_JOB_ID; mkdir -p $W/entry $W/tools $W/run $W/tmp
trap 'rm -rf "$W"' EXIT
(cd "$HP_WORK/upstream/cmix-neif-2.0" && tar cf - --exclude=./.git .) | tar xf - -C "$W/entry"
cat > $W/run.sh <<'EOS'
set -uo pipefail
W=$1; ENWIK9=$2; NREC=$3
JOBS=2 bash $W/entry/training/tf/1_dump/build_dump_tools.sh $W/entry $W/tools trace > $W/build.log 2>&1 || { tail -30 $W/build.log; exit 1; }
cd $W/run
cp $W/entry/dictionary/english.dic .dict
cp $W/entry/src/readalike_prepr/data/new_article_order .new_article_order
cp $W/entry/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 .
CMIX_BITL_TRACE=$PWD/spur.bin CMIX_BITL_TRACE_AUX=$PWD/kanal.bin CMIX_BITL_TRACE_AUX_PROJ=128 \
  $W/tools/cmix_trace -e $ENWIK9 out > enc.log 2>&1 &
P=$!
LIM=$((20 + 164 * NREC))
while kill -0 $P 2>/dev/null; do
  s=$(stat -c %s spur.bin 2>/dev/null || echo 0)
  if [ "$s" -ge "$LIM" ]; then kill $P; break; fi
  sleep 20
done
wait $P 2>/dev/null
ls -la; tail -5 enc.log
EOS
apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B "$W" -B "$W/tmp:/tmp" --pwd "$W" \
  "$HP_SIF" bash "$W/run.sh" "$W" "$HP_ENWIK9" "$NREC"
cp $W/run/spur.bin $W/run/kanal.bin $W/run/enc.log $OUT/ && echo "done $(date -u +%FT%TZ) nrec=$NREC" > $OUT/DONE
ls -la $OUT
