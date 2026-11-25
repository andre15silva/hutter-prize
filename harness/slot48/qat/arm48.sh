#!/bin/bash
# arm48.sh (slot 48): ONE ladder QAT arm on a slot-33 rung, then bake + strict in-sample evaluation + per-epoch code stats.
#   sbatch -A <acct> --gpus=1 -C thin -t <T> -J hp-gpu-48-<arm> -o <log> --export=ALL,ARM=<name>,RUNG=k20,MODE=dq8|ecsq|c1,
#          LAM=<dq_fq lambda or C1 lambda>,EPOCHS=<n> arm48.sh
# MODE c1  : upstream scalar QAT (fakequant + C1 size term, lambda = LAM in upstream units)          = the project's recipe
# MODE ecsq: scalar levels chosen by forward RDO (argmin (x-L)^2 + LAM bits), no C1                  = matched control
# MODE dq8 : 8-state dependent quantisation chosen by forward Viterbi with the same cost, no C1
# Recipe otherwise = upstream chain/06_qat.json (lr 5e-4, cosine_exact 1 -> 0.025 over the arm, fakequant, scale init,
# init_opt = the rung parent's moments) with the rung's geometry; parent = slot 33's cooled rung trunk ctl.c128.
set -x
set -uo pipefail
: "${ARM:?}" "${RUNG:?}" "${MODE:?}" "${LAM:?}" "${EPOCHS:?}"
HPG=/proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu
source "$HPG/train_env.sh"
HERE=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/48/harness/slot48/qat
JOB="${SLURM_JOB_ID:-manual$$}"
case "$RUNG" in k10) GEOM='"d_model": 60, "d_head": 20, "kimi_linear_d_head": 20, "d_mlp": 320';;
                k20) GEOM='"d_model": 42, "d_head": 14, "kimi_linear_d_head": 14, "d_mlp": 224';;
                k40) GEOM='"d_model": 30, "d_head": 10, "kimi_linear_d_head": 10, "d_mlp": 160';; esac
PKGROOT=$HP_WORK/pkg/s33-$RUNG
PAR=$HP_WORK/runs/33-ladder/$RUNG/scratch/ctl.c128/train
A=$HP_WORK/runs/48-wcode/qat/$RUNG/$ARM; RUN=$A/jobs/$JOB
mkdir -p "$RUN" "$A/init"
SNAP=$RUN/snap; mkdir -p $SNAP; cp $HERE/*.py $HERE/*.sh $HERE/../qeval48.py $HERE/../qeval_lib.py $SNAP/
( cd $HERE && git rev-parse HEAD && git status --short . ) > $RUN/VERSION 2>&1
date -u +%FT%TZ; hostname; nvidia-smi --query-gpu=name --format=csv
NGPU="${NGPU:-1}"
LOCAL="/scratch/local/hp-48-$JOB"; mkdir -p "$LOCAL" 2>/dev/null || { LOCAL="/dev/shm/hp-48-$JOB"; mkdir -p "$LOCAL"; }
trap 'rm -rf "$LOCAL"' EXIT
export HP_CACHE_DIR="$LOCAL/cache"
hp_train_env "$LOCAL/pkg"
STAGE_STREAMS=12 bash "$HPG/stage_pkg.sh" "$PKGROOT" "$LOCAL/pkg" copy || exit 5
export TFT_OPTIMIZER_BATCH_TOKENS=131072 TFT_MICRO_BATCH_TOKENS=131072   # slot 33 ladder: one micro-batch per step
export PYTHONPATH="$SNAP${PYTHONPATH:+:$PYTHONPATH}"
export DQ48_MODE=$MODE DQ48_LAMBDA=$LAM DQ48_TABLES=$A/train/dq_tables.pt
[ "$MODE" = c1 ] && export DQ48_MODE=none
T0=$(date +%s)
if [ "${EVAL_ONLY:-0}" != 1 ]; then
if [ ! -s "$A/cfg.json" ]; then
  "$HP_PY" -I "$HP_T3/mlp_lift.py" "$PAR/model.tch" "$A/init/start.tch" || exit 6
  "$HP_PY" - "$A/init/start.tch" "$A/init/mixed_q7.npz" <<'EOF' || exit 6
import sys, numpy as np, torch
full = np.load("/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/04-qgap/full/arms/p2l2x20/init/mixed_q7.npz")
sd = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
out = {k: np.full(sd[k[: -len(".quantize_weight")] + ".weight"].shape[0], 7.0, np.float32) for k in full.files}
np.savez(sys.argv[2], **out); print("mixed: %d quantizers, all 7" % len(out))
EOF
  E='c["overrides"].update({'"$GEOM"'}); c["name"]="s48_'"$ARM"'"; c["out"]="'"$A"'/train"; c["init"]="'"$A"'/init/start.tch"; '
  E="$E"'c["mixed"]="'"$A"'/init/mixed_q7.npz"; c["init_opt"]="'"$PAR"'/state/opt.pt"; c["epochs"]='"$EPOCHS"'; '
  E="$E"'c["eval_epochs"]=[]; c["keep_every"]=1; c["keep_epochs"]=['"$EPOCHS"']; c["probe"]={"batches": 4}; c["scale_steps"]=64; '
  if [ "$MODE" = c1 ]; then E="$E"'c["rate_term"]["lambda"]='"$LAM"'; '; else E="$E"'c.pop("rate_term", None); '; fi
  "$HP_PY" "$HPG/mkcfg.py" "$HP_T3/chain/06_qat.json" "$A/cfg.json" "$E" || exit 6
fi
if [ ! -s "$A/init/state0/state.json" ]; then
  rm -rf "$A/train"
  "$HP_PY" "$HPG/mkcfg.py" "$A/cfg.json" "$RUN/init.json" 'c["init_only"]=True' || exit 6
  bash "$HPG/trun.sh" "$NGPU" "$SNAP/rx7r_dq.py" "$RUN/init.json" > "$RUN/init.log" 2>&1 || { tail -30 "$RUN/init.log"; exit 6; }
  cp -r "$A/train/state" "$A/init/state0"
fi
echo "init done $(( $(date +%s) - T0 )) s"
bash "$HPG/trun.sh" "$NGPU" "$SNAP/rx7r_dq.py" "$A/cfg.json" > "$RUN/train.log" 2>&1
grep -h "^EPOCH\|PROBE\|dq_fq\|rate_term\|Error\|error" "$RUN/train.log" | tail -40
echo "train done $(( $(date +%s) - T0 )) s"
grep -q '"tag": "final"' "$A/train/result.json" 2>/dev/null || { echo "training incomplete"; exit 7; }
# bake + code statistics (final model and every epoch milestone), then strict evaluation of the baked final model
"$HP_PY" "$SNAP/bake48.py" "$A" "$MODE" "$LAM" > "$RUN/bake.log" 2>&1 || { tail -30 "$RUN/bake.log"; exit 8; }
tail -20 "$RUN/bake.log"
fi   # EVAL_ONLY
mkdir -p "$A/strict"
"$HP_PY" "$HPG/mkcfg.py" "$HP_T3/chain/00_start_arch.json" "$A/strict/cfg.json" \
  'c["overrides"]["window_size"]=2048; c["overrides"].update({'"$GEOM"'}); c["eval"]=True; c["epochs"]=0; c["name"]="s48_'"$ARM"'_strict"; c["phase"]="fp32"; c["eval_phase"]="'"${EVAL_PHASE:-qat}"'"; c["out"]="'"$A"'/strict"; c["base_init"]="'"$A"'/baked/model.tch"; c["mixed"]="'"$A"'/init/mixed_q7.npz"; c["parent_init"]=None; c["eval_stride"]=1; c["variants"]=[{"name": "strict", "state": "base", "ops": []}]' || exit 9
( cd "$HP_T3/tree" && "$HP_PY" -m torch.distributed.run --nproc_per_node "$NGPU" --master_port "$(hp_port)" "$SNAP/qeval48.py" "$A/strict/cfg.json" ) > "$RUN/strict.log" 2>&1
grep EVAL45 "$RUN/strict.log"
echo "all done $(( $(date +%s) - T0 )) s"
