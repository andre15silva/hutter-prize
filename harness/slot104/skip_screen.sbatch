#!/bin/bash
#SBATCH -J hp-104-skipscreen
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 03:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/104-skip-path/logs/%x-%j.out
# Slot 104 (J126) screen: skip-path context arms on slot 45's wide per-bit dumps (primary 50-75 MB, then 18.9-25 MB).
# Runs a frozen copy of the script (copied to $OUT/bin at submission).
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
OUT=$HP_RUNS/104-skip-path
PY="apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj $HP_SIF python3"
D=$HP_RUNS/45-headroom
$PY $OUT/bin/skip_screen.py --bits $D/l1/p2l2x20-wide/l1_bits.bin --bytes $D/l1/p2l2x20-wide/l1_dump.bin \
  --out $OUT/screen_50-75.json
$PY $OUT/bin/skip_screen.py --bits $D/l1a/p2l2x20-wideA/l1_bits.bin --bytes $D/l1a/p2l2x20-wideA/l1_dump.bin \
  --out $OUT/screen_18.9-25.json
