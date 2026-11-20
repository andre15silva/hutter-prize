#!/bin/bash
#SBATCH -J hp-gpu-17
#SBATCH -C thin
#SBATCH --gpus=1
#SBATCH -t 03:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/17-steer/gpu/%x-%j.out
# Slot 17: oracle per-document steering inside the frozen shipped transformer (steer_mid.py), 1 GPU.
#   sbatch -A $HP_ACCOUNT harness/explore17/steer_mid.sbatch      (from the slot-17 worktree)
# Uses slot 07's harness/gpu (train_env.sh, mkcfg.py, trun.sh) and the same package staging as dyneval.sbatch.
set -uo pipefail
W=/proj/assert-berzelius/users/x_andaf/hutter-prize-work
SRC=$W/wt/07-dyneval/harness
source "$SRC/env.sh"
JOB="${SLURM_JOB_ID:-manual$$}"
OUT="$W/runs/17-steer/gpu"
mkdir -p "$OUT"
HPG="$SRC/gpu"
source "$HPG/train_env.sh"
LOCAL="/scratch/local/hp-17-$JOB"; mkdir -p "$LOCAL/pkg"
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
ROOT="$HP_WORK/pkg/neif2-full"
for f in article-boundaries.int32 doc-last-ziel.int32 doc-rows.int64 title-lengths.int32 z3-prior0.float16 \
         dump-meta.json kennzahlen.json vocab-bitmap.u8 zonenmaske.u8 seiten.tsv zeilen.dump ppmd-bytes.uint8; do
  cp "$ROOT/pkg/$f" "$LOCAL/pkg/$f" || exit 5
done
ln -s "$ROOT/priors/ppmd-probs.float16" "$LOCAL/pkg/ppmd-probs.float16"
hp_train_env "$LOCAL/pkg"
CFG="$OUT/cfg-$JOB.json"
"$HP_PY" "$HPG/mkcfg.py" "$HP_T3/chain/00_start_arch.json" "$CFG" \
  'import json; c["overrides"]["window_size"]=2048; c["phase"]="fp32"; c["epochs"]=0; c["name"]="s17"; c["out"]="'"$OUT"'"; c["init"]="'"$HP_TRAIN/state/neif2-shipped/strict.tch"'"; c.update({"slices":[{"name":"A19","row_start":23676465,"rows":2000000},{"name":"B150","row_start":163926263,"rows":2000000}],"layers":[7,11],"iters":15,"ranks":[1,4,16]})'
bash "$HPG/trun.sh" 1 "$W/wt/17/harness/explore17/steer_mid.py" "$CFG" 2>&1 | grep -v "make_block_ptr is deprecated" | tee "$OUT/log-$JOB.txt"
exit ${PIPESTATUS[0]}
