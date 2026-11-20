#!/bin/bash
#SBATCH -J hp-17-bits
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=7G
#SBATCH -t 04:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/17-steer/%x-%j.out
# slot 17: bit-level screen. args: RUN (dir with l1_dump.bin + l1_bits.bin) Z0 TB
set -euo pipefail
W=/proj/assert-berzelius/users/x_andaf/hutter-prize-work
echo "run=$RUN"; date -u
$W/runs/17-steer/bitscreen $RUN/l1_dump.bin $RUN/l1_bits.bin ${Z0:-18930000} ${TB:-22} ${LR:-0.002} ${APMR:-0.02} ${APMW:-0.75} ${L2:-0}
date -u
