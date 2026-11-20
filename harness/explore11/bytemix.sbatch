#!/bin/bash
#SBATCH -J hp11-bmix
#SBATCH -p berzelius-cpu
#SBATCH -c 2
#SBATCH -t 01:00:00
W=/scratch/local/hp11m-$SLURM_JOB_ID; mkdir -p $W
apptainer exec --cleanenv --no-home -B /proj -B $W /proj/assert-berzelius/users/x_andaf/hutter-prize-work/containers/hp-build.sif clang++-18 -O2 -std=c++17 /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/11/harness/explore11/byte_mix.cpp -o $W/m && apptainer exec --cleanenv --no-home -B /proj -B $W /proj/assert-berzelius/users/x_andaf/hutter-prize-work/containers/hp-build.sif $W/m /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/09-dump10/09-dump/l1_dump.bin 15523914
