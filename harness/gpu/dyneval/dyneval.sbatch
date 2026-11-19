#!/bin/bash
#SBATCH -J hp-gpu-07
#SBATCH -C thin
#SBATCH --gpus=1
#SBATCH -t 02:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/07-dyneval/logs/%x-%j.out
# Slot 07: one dynamic-evaluation plan (dyneval.py) in a 1-GPU job.
#   sbatch -A $HP_ACCOUNT -J hp-gpu-07-<tag> --export=ALL,PLAN=<plan json under harness/gpu/dyneval/plans>,TAG=<run dir> \
#          harness/gpu/dyneval/dyneval.sbatch
# Snapshots harness/ of the slot-07 worktree into the run directory first (later edits cannot change the job).
# Results: $HP_WORK/runs/07-dyneval/<TAG>/ (resumable: variants with a result are skipped).
# Package: small files + row dump + token bytes copied to node-local disk, the 203-GB prior file LINKED (only the
# rows of the slices are read, through the page cache, from /proj).
set -uo pipefail
: "${PLAN:?}" "${TAG:?}"
SRC=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/07-dyneval/harness
source "$SRC/env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
OUT="$HP_WORK/runs/07-dyneval/$TAG"
SNAP="$OUT/snap/$JOB"
mkdir -p "$SNAP/harness" "$OUT"
cp -r "$SRC/gpu" "$SNAP/harness/"; cp "$SRC/env.sh" "$SNAP/harness/"
( cd "$SRC" && git rev-parse HEAD && git status --short . ) > "$SNAP/harness/VERSION" 2>&1 || true
HPG="$SNAP/harness/gpu"
source "$HPG/train_env.sh"
date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
LOCAL="/scratch/local/hp-07-$JOB"; mkdir -p "$LOCAL/pkg"
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
ROOT="$HP_WORK/pkg/neif2-full"
t0=$(date +%s)
for f in article-boundaries.int32 doc-last-ziel.int32 doc-rows.int64 title-lengths.int32 z3-prior0.float16 \
         dump-meta.json kennzahlen.json vocab-bitmap.u8 zonenmaske.u8 seiten.tsv zeilen.dump ppmd-bytes.uint8; do
  cp "$ROOT/pkg/$f" "$LOCAL/pkg/$f" || exit 5
done
ln -s "$ROOT/priors/ppmd-probs.float16" "$LOCAL/pkg/ppmd-probs.float16"
echo "stage: $(( $(date +%s) - t0 )) s"
hp_train_env "$LOCAL/pkg"
CFG="$OUT/cfg-$JOB.json"
"$HP_PY" "$HPG/mkcfg.py" "$HP_T3/chain/00_start_arch.json" "$CFG" \
  'import json; c["overrides"]["window_size"]=2048; c["phase"]="fp32"; c["epochs"]=0; c["name"]="d07_'"$TAG"'"; c["out"]="'"$OUT"'"; c["init"]="'"$HP_TRAIN/state/neif2-shipped/strict.tch"'"; c.update(json.load(open("'"$HPG/dyneval/plans/$PLAN"'")))'
cp "$HPG/dyneval/plans/$PLAN" "$OUT/plan-$JOB.json"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -l 10 > "$OUT/gpu-$JOB.csv" 2>/dev/null & SMI=$!
bash "$HPG/trun.sh" 1 "$HPG/dyneval/dyneval.py" "$CFG" 2>&1 | grep -v "make_block_ptr is deprecated" | tee "$OUT/log-$JOB.txt"
RC=${PIPESTATUS[0]}
kill $SMI 2>/dev/null
echo "exit=$RC end=$(date -u +%FT%TZ) wall=$(( $(date +%s) - t0 )) s"
exit $RC
