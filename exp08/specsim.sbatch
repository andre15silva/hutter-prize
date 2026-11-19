#!/bin/bash
#SBATCH -J hp08-specsim
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 01:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
P=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/neif2-full
echo "node=$(hostname) job=$SLURM_JOB_ID $(date -u +%FT%TZ)"
cd /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/08/exp08
# match part done in job 18363787 (out/full_match.txt)
for fr in 0.05 0.25 0.45 0.65 0.85; do
  ./specsim $P/pkg/zeilen.dump $P/priors $fr 5000000 out/rows_$fr.dr > out/full_ppmd_$fr.txt
done
echo "end $(date -u +%FT%TZ)"
