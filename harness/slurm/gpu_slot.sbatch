#!/bin/bash
#SBATCH -J hp-gpu
#SBATCH -C thin
#SBATCH --gpus=1
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# GPU job with late binding. GPU jobs wait many hours in the queue here, so the job is submitted
# early and executes whatever script is bound to its SLOT name when it finally starts:
#     $HP_WORK/gpu-queue/$SLOT.sh
# If no script is bound by then, the job exits at once (no idle GPU time is charged beyond seconds).
#
#   sbatch -A $HP_ACCOUNT --gpus=4 -t 24:00:00 --export=ALL,SLOT=train-a harness/slurm/gpu_slot.sbatch
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${SLOT:?}"
S="$HP_WORK/gpu-queue/$SLOT.sh"
echo "slot=$SLOT job=$SLURM_JOB_ID node=$(hostname) gpus=${SLURM_GPUS:-?} start=$(date -u +%FT%TZ)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
if [ ! -s "$S" ]; then echo "no script bound to slot $SLOT ($S): exiting"; exit 0; fi
cp "$S" "$HP_WORK/gpu-queue/$SLOT.ran-$SLURM_JOB_ID.sh"
bash "$S"; RC=$?
echo "slot=$SLOT exit=$RC end=$(date -u +%FT%TZ)"
exit $RC
