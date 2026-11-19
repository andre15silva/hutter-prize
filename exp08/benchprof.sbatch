#!/bin/bash
#SBATCH -J hp08-bprof
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
P=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/neif2-full
cd /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/08/exp08
echo "node=$(hostname) job=$SLURM_JOB_ID $(date -u +%FT%TZ)"
CORE=$(taskset -pc $$ | sed 's/.*: //; s/[-,].*//')
./mkrows $P/pkg/zeilen.dump $P/priors 0.50 20000 /scratch/local/rows.bin
apptainer exec --cleanenv --no-home -B /proj -B /scratch/local $HP_SIF taskset -c $CORE ./bench_block_prof ../compressor/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 /scratch/local/rows.bin 20000 2
