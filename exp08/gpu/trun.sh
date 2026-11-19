#!/bin/bash
# trun.sh <ranks> <script in 3_train/tree> <cfg.json>: one distributed run in the directory of upstream's
# training scripts, as `run` in upstream's reproduce.sh. Needs the environment of train_env.sh (hp_train_env).
set -euo pipefail
: "${HP_T3:?source train_env.sh and call hp_train_env first}" "${TFT_TREE:?}" "${PKG:?}"
PORT="${HP_PORT:-$(( 20000 + ${SLURM_JOB_ID:-$$} % 20000 ))}"
cd "$HP_T3/tree"
exec "$HP_PY" -m torch.distributed.run --nproc_per_node "$1" --master_port "$PORT" "$2" "$3"
