#!/bin/bash
#SBATCH -J hp03-q4docs
#SBATCH -p berzelius-cpu
#SBATCH -c 8
#SBATCH -t 01:30:00
# Q4(b): documents and context on the fed rows of the full dump run (q4_dump.sbatch), with the
# package's own document construction; word-type overlap between neighbouring pages.
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
A=$HP_WORK/wt/03-anatomy/harness/analysis
R=$HP_WORK/runs/03-anatomy
PY=$HP_WORK/venvs/train-env/.venv/bin/python
export OMP_NUM_THREADS=8
/usr/bin/time -v $PY -I $A/q4_docs.py $HP_WORK/wt/baseline-neif2/compressor/training/tf/2_package \
  $R/dump/paket-zeilen.bin $R/dump/zonenmaske.u8 $R/bed/censpruef_strom.bin $R/q4_docs --c40 $HP_WORK/pkg/neif2-c40 2>&1
