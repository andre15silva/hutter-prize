#!/bin/bash
#SBATCH -J hp-108-rt
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=11500M
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
# Slot 108: decodability of one L1 build on a short prefix: harness/slurm/ltrun.sbatch MODE=enc (real -e path, stop
# after stream byte STOP, keep stream + container + coder input) and then MODE=dec (decompressor path on the same
# image, L1_DECODE=1 L1_DSTOP=STOP, decoded bytes compared with the encoder's coder input), one after the other in
# one job.
#   sbatch -A berzelius-2026-371 --export=ALL,BUILD=108-l1-f,OUTDIR=$HP_RUNS/108-floor/rt,STOP=2505350 harness/slot108/rt.sbatch
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${BUILD:?}" "${OUTDIR:?}" "${STOP:?}"
LT="$HP_WORK/wt/108/harness/slurm/ltrun.sbatch"   # (sbatch runs a spooled copy of this file: no $0 paths)
MODE=enc bash "$LT" || exit 1
MODE=dec bash "$LT"
grep -h '^roundtrip=' "$OUTDIR/dec.env"
