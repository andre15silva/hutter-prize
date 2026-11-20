#!/bin/bash
#SBATCH -J hp11-bitlb
#SBATCH -p berzelius-cpu
#SBATCH -c 2
#SBATCH -t 00:20:00
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
W=/scratch/local/hp11b-$SLURM_JOB_ID; mkdir -p $W
apptainer exec --cleanenv --no-home -B /proj -B $W $HP_SIF clang++-18 -O3 -std=c++17 -march=x86-64-v3 -mtune=znver2 -ffp-model=precise -ffp-contract=off /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/11/harness/explore11/bitl_bench.cpp -o $W/b && apptainer exec --cleanenv --no-home -B /proj -B $W $HP_SIF $W/b
lscpu | grep "Model name"
