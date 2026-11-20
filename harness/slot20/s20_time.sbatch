#!/bin/bash
#SBATCH -J hp20-time
#SBATCH -p berzelius-cpu
#SBATCH -c 2
#SBATCH -t 02:30:00
# Slot 20: serial, pinned timing of window arms on one core (row_win, same fixture), ABAB order.
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
R=$HP_WORK/runs/20-reach
WT=$HP_WORK/upstream/cmix-neif-2.0/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
FX=$R/fx_c40_300x8192.bin
CORE=$(taskset -cp $$ | sed 's/.*: //' | cut -d, -f1 | cut -d- -f1)
OUT=$R/time_$SLURM_JOB_ID.txt
for w in 2048,2048,2048,2048 512,512,512,512 2048,2048,2048,2048 1024,1024,1024,1024 512,512,512,512 1024,1024,1024,1024; do
  o=$(APPTAINERENV_TF_WINS=$w apptainer exec --cleanenv --no-home -B /proj "$HP_SIF" taskset -c $CORE $R/row_win $WT $FX 2>&1 | tail -1)
  echo "$w $(echo $o | grep -o 'bits_per_token=[^ ]*') $(echo $o | grep -o 'attn_n=[^ ]*') $(echo $o | grep -o 'secs=[^ ]*')" | tee -a $OUT
done
