#!/bin/bash
#SBATCH -J hp08-bench
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
P=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/neif2-full
cd /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/08/exp08
echo "node=$(hostname) job=$SLURM_JOB_ID $(date -u +%FT%TZ) cpus=$(taskset -pc $$)"
lscpu | grep -E "Model name|L2|L3"
CORE=$(taskset -pc $$ | sed 's/.*: //; s/[-,].*//')
for fr in 0.15 0.50 0.85; do
  ./mkrows $P/pkg/zeilen.dump $P/priors $fr 20000 /scratch/local/rows_$fr.bin
done
for fr in 0.15 0.50 0.85; do
  echo "=== region $fr"
  apptainer exec --cleanenv --no-home -B /proj -B /scratch/local $HP_SIF taskset -c $CORE ./bench_block ../compressor/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 /scratch/local/rows_$fr.bin 20000 5
done
echo "end $(date -u +%FT%TZ)"
