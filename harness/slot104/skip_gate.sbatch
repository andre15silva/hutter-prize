#!/bin/bash
#SBATCH -J hp-104-skipgate
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/104-skip-path/logs/%x-%j.out
# Slot 104 follow-up diagnostic: gate vs floor stage vs final on skip bits, and a floor stage with the gate's
# continuous probability as prior. Frozen copies in $OUT/bin.
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
OUT=$HP_RUNS/104-skip-path
PY="apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj $HP_SIF python3"
D=$HP_RUNS/45-headroom
$PY $OUT/bin/skip_gate.py --bits $D/l1/p2l2x20-wide/l1_bits.bin --out $OUT/gate_50-75.json
$PY $OUT/bin/skip_gate.py --bits $D/l1a/p2l2x20-wideA/l1_bits.bin --out $OUT/gate_18.9-25.json
