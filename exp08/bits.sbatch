#!/bin/bash
#SBATCH -J hp08-bits
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
P=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/neif2-full
cd /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/08/exp08
echo "node=$(hostname) job=$SLURM_JOB_ID $(date -u +%FT%TZ)"
ARGS=""
for fr in 0.10 0.30 0.50 0.70 0.90; do
  ./mkrows $P/pkg/zeilen.dump $P/priors $fr 100000 /scratch/local/r_$fr.bin
  apptainer exec --cleanenv --no-home -B /proj -B /scratch/local $HP_SIF ./bench_bits ../compressor/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 /scratch/local/r_$fr.bin 100000 /scratch/local/p_$fr.f32 &
  ARGS="$ARGS /scratch/local/r_$fr.bin /scratch/local/p_$fr.f32"
  [ "$fr" = 0.50 ] && wait
done
wait
/proj/assert-berzelius/users/x_andaf/hutter-prize-work/venvs/train-env/.venv/bin/python rowclass.py $P/pkg/vocab-bitmap.u8 $ARGS
echo "end $(date -u +%FT%TZ)"
