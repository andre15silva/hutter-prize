#!/bin/bash
#SBATCH -J hp12-bintree
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 01:00:00
# Slot 12 family 7: binary decomposition of the coder alphabet, exact PPMd+bit-CM mixing proxy on C40 slices.
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
D=$HP_WORK/wt/12/harness/explore/12/bintree; P=$HP_WORK/pkg/neif2-c40/priors
for start in 1500000 9000000 17000000; do
  for t in "byte 1" "huff 1" "freq 1" "rand 1" "rand 2"; do
    set -- $t
    apptainer exec --cleanenv --no-home -B /proj $HP_SIF $D/bintree $P/ppmd-bytes.uint8 $P/ppmd-probs.float16 $start 5000000 $1 $2 &
  done
  wait
done
