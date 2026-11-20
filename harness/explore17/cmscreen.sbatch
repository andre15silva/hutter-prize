#!/bin/bash
#SBATCH -J hp-17-cms
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=7G
#SBATCH -t 06:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/17-steer/%x-%j.out
# slot 17: context-model screen on slot 09's L1 dump (job 18364229). args: Z0 END TB
set -euo pipefail
W=/proj/assert-berzelius/users/x_andaf/hutter-prize-work
cp $W/runs/09-dump10/09-dump/l1_dump.bin /scratch/local/l1_dump_$SLURM_JOB_ID.bin
trap 'rm -f /scratch/local/l1_dump_$SLURM_JOB_ID.bin' EXIT
date -u
$W/runs/17-steer/cmscreen /scratch/local/l1_dump_$SLURM_JOB_ID.bin $Z0 $END ${TB:-22} ${BASE:-0}
date -u
