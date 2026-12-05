#!/bin/bash
# Slot 80: slot 40's finish (stk1's recipe) on a finished QAT arm, both epochs in ONE job (one allocation, no idle GPUs):
#   (1) frz.sh: 1 epoch at the arm's final lr (mult 0.025, size term on, rx7r resume of the arm's state) with the
#       oscillating codes (FREEZE_NPZ, >= 2 flips over e15-e20) frozen; Muon wd FRZ_MUON_WD (b80w: 0 = its QAT recipe;
#       stk1 used rx7r's 0.1 because p2l2x20 did); the strict eval of this intermediate is skipped (SKIP_STRICT=1, budget);
#   (2) fp32fin.sh: epoch 1 of the 16-epoch 07_fp32 plan (lr 1e-7 -> x1e-8, fresh optimizer, no size term) from (1)'s
#       state, with rx3a's in-run full strict eval at e1 (= how stk1 was scored).
# Env: FIN_PARENT (finished QAT arm dir), FIN_NAME (b80w), FREEZE_NPZ, PKGROOT, FRZ_MUON_WD, NGPU (= parent's world), WATCH_REF.
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"   # HP_PY (job 18597792 died here without it, after a complete freeze epoch)
: "${FIN_PARENT:?}" "${FIN_NAME:?}" "${FREEZE_NPZ:?}" "${PKGROOT:?}"
F="$HP_WORK/runs/80-bundle/frz/${FIN_NAME}_frz1"
ep() { "$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["epoch"])' "$1" 2>/dev/null || echo -1; }
PE=$(ep "$FIN_PARENT/train/state/state.json")
if [ "$(ep "$F/train/state/state.json")" -eq $(( PE + 1 )) ]; then
  echo "fin80: freeze epoch already done ($F, state epoch $(( PE + 1 ))): skipped"
else
  PARENT_ARM="$FIN_PARENT" ARMS="${FIN_NAME}_frz1:frz:-1:$FIN_PARENT" EPOCHS_MORE=1 SKIP_STRICT=1 \
    bash "$HPG/fp32fin/frz.sh"
fi
FE=$(ep "$F/train/state/state.json")
[ "$FE" -eq $(( PE + 1 )) ] || { echo "fin80: freeze epoch did not finish (state epoch $FE, want $(( PE + 1 )))"; exit 7; }
ARM="${FIN_NAME}_fin" PARENT_ARM="$F" INIT_MODEL="$F/train/state/model.tch" MIXED="${MIXED:-$FIN_PARENT/init/mixed_q7.npz}" \
  PLAN=16 STOP=1 LR=1e-7 FINAL_MULT=1e-8 bash "$HPG/fp32fin/fp32fin.sh"
