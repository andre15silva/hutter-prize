#!/bin/bash
# Slot 99 (idea I30): slot 40's finish with a SECOND frozen epoch, on b80w:
#   b80w QAT e20 -> b80w_frz1 (slot 80, job 18597792, reused) -> b80w_frz2 -> 07_fp32 epoch 1  vs  b80w_fin (frz1 -> fp32).
# Two Slurm jobs (worlds differ, as for b80w_fin):
#   FIN_STAGE=frz  (2 A100 = b80w's world, rx7r resume): frz.sh, one more epoch at lr mult 0.025, size term on, the same
#                  895,904 codes (b80w_freeze_k2.npz) held at their majority value, Muon wd 0 (FRZ_MUON_WD), strict eval on.
#   FIN_STAGE=fp32 (4 A100 = b80w_fin's fp32 world): fp32fin.sh, epoch 1 of the 16-epoch 07_fp32 plan from frz2's state,
#                  rx3a's in-run full strict eval at e1. Refuses to start unless frz2's state is at epoch FRZ1_EPOCH+1
#                  (frz.sh copies the parent state first, so a failed frz2 would otherwise silently re-run b80w_fin).
# Env: FIN_STAGE, FRZ1 (b80w_frz1 dir), FIN_PARENT (b80w arm dir, for mixed_q7.npz), FREEZE_NPZ, PKGROOT, FRZ_MUON_WD,
#      NGPU, FIN_RUNS (run tree under $HP_WORK/runs), WATCH_REF (fp32 only).
set -uo pipefail
HPG="${HPG:?run through the launcher}"
source "$HPG/train_env.sh"
: "${FIN_STAGE:?}" "${FRZ1:?}" "${FIN_PARENT:?}" "${FREEZE_NPZ:?}" "${PKGROOT:?}" "${FIN_RUNS:?}"
export FIN_RUNS
F2="$HP_WORK/runs/$FIN_RUNS/frz/b80w_frz2"
ep() { "$HP_PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["epoch"])' "$1" 2>/dev/null || echo -1; }
E1=$(ep "$FRZ1/train/state/state.json")
case "$FIN_STAGE" in
  frz)
    PARENT_ARM="$FRZ1" ARMS="b80w_frz2:frz:-1:$FRZ1" EPOCHS_MORE=1 bash "$HPG/fp32fin/frz.sh"
    E2=$(ep "$F2/train/state/state.json")
    [ "$E2" -eq $(( E1 + 1 )) ] || { echo "fin99: frz2 did not finish (state epoch $E2, want $(( E1 + 1 )))"; exit 7; }
    echo "fin99: frz2 done at epoch $E2" ;;
  fp32)
    E2=$(ep "$F2/train/state/state.json")
    [ "$E2" -eq $(( E1 + 1 )) ] || { echo "fin99: frz2 state epoch $E2, want $(( E1 + 1 )): refusing the fp32 stage"; exit 7; }
    ARM=b80w_frz2_fin PARENT_ARM="$F2" INIT_MODEL="$F2/train/state/model.tch" MIXED="$FIN_PARENT/init/mixed_q7.npz" \
      PLAN=16 STOP=1 LR=1e-7 FINAL_MULT=1e-8 bash "$HPG/fp32fin/fp32fin.sh" ;;
  *) echo "fin99: FIN_STAGE must be frz or fp32"; exit 2 ;;
esac
