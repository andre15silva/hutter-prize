#!/bin/bash
#SBATCH -J hp-97-refit
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 01:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/97-crumbs/logs/%x-%j.out
# Slot 97 (d): export slot 89's codes-frozen row-scale refit of b80w_fin (job 18650947, runs/89-gap/srefit/model.tch)
# to an NP2 container with slot 80's own export scripts, after a control export of b80w_fin's model that must
# reproduce the shipped container (sha256 11bcf1d7...).  CPU only.
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
export HP_GPU_DIR=$HP_WORK/wt/80/harness/gpu
S=$HP_WORK/runs/80-bundle/b80w_fin/export/scripts
NPZ=$HP_WORK/runs/04-qgap/full/arms/b80w/init/mixed_q7.npz
O=$HP_WORK/runs/97-crumbs/refit
mkdir -p $O
bash $S/tch_to_container.sh $HP_WORK/runs/80-bundle/b80w_fin/train/milestones/e0001/model.tch $O/ctl "$NPZ" > $O/ctl.log 2>&1
grep '^CONTAINER' $O/ctl.log | tail -1
bash $S/tch_to_container.sh $HP_WORK/runs/89-gap/srefit/model.tch $O/refit "$NPZ" > $O/refit.log 2>&1
grep '^CONTAINER' $O/refit.log | tail -1
cmp -l $O/ctl/raw.bin $O/refit/raw.bin | wc -l | sed 's/^/raw_bytes_differing=/'
