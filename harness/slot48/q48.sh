#!/bin/bash
# Slot 48 GPU job (copy of slot 45 q45.sh): stage a package to node-local disk, then run qeval48.py over a variant list.
#   sbatch -A $HP_ACCOUNT --gpus=1 -C thin -t <hh:mm:ss> -J hp-gpu-48 -o <log> --export=ALL,VLIST=<variants.json>,PKGROOT=<pkg>,OUT=<dir>,STRIDE=<k>[,SCRIPT=grad48.py,EXTRA=<python statements on c>] q48.sh
# The script and qeval48.py are copied to OUT/snap first, so later edits cannot change a running job.
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
: "${PKGROOT:?}" "${OUT:?}"; VLIST="${VLIST:-}"
STRIDE="${STRIDE:-2}"; NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU')}"; [ "${NGPU:-0}" -ge 1 ] || NGPU=1
JOB="${SLURM_JOB_ID:-manual$$}"
HERE=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/48/harness/slot48
SNAP="$OUT/snap-$JOB"; mkdir -p "$SNAP"; SCRIPT="${SCRIPT:-qeval48.py}"; EXTRA="${EXTRA:-}"
cp "$HERE"/qeval48.py "$HERE"/grad48.py "$HERE"/qeval_lib.py "$HERE"/q48.sh "$SNAP/"; [ -n "$VLIST" ] && cp "$VLIST" "$SNAP/"
( cd "$HERE" && git rev-parse HEAD && git status --short . ) > "$SNAP/VERSION" 2>&1
date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=index,name,memory.total --format=csv
LOCAL="/scratch/local/hp-48-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-48-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
t0=$(date +%s)
STAGE_STREAMS=12 bash "$HP_GPU_DIR/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy || exit 5
echo "staged in $(( $(date +%s) - t0 )) s"
A=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/04-qgap/full
"$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$HP_T3/chain/00_start_arch.json" "$SNAP/cfg.json" \
  'c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["name"]="q48"; c["phase"]="fp32"; c["out"]="'"$OUT"'"; c["base_init"]="'"$A"'/arms/p2l2x20/train/model.tch"; c["mixed"]="'"$A"'/arms/p2l2x20/init/mixed_q7.npz"; c["parent_init"]="'"$A"'/parent2/train/model.tch"; c["eval_stride"]='"$STRIDE"'; c["slice_stride"]='"$STRIDE"'; import json as _j; c["variants"]=_j.load(open("'"$SNAP/$(basename "${VLIST:-none}")"'")) if "'"$VLIST"'" else []; '"$EXTRA"'' || exit 6
cd "$HP_T3/tree" && "$HP_PY" -m torch.distributed.run --nproc_per_node "$NGPU" --master_port "$(hp_port)" "$SNAP/$SCRIPT" "$SNAP/cfg.json"
RC=$?
echo "exit=$RC end=$(date -u +%FT%TZ) wall_s=$(( $(date +%s) - t0 ))"
exit $RC
