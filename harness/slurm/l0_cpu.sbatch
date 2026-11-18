#!/bin/bash
#SBATCH -J hp01-cpu
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out
# Slot 01: small CPU-side checks of the trainer pipeline. Runs the command line given in CMD on a compute node.
#   sbatch -A $HP_ACCOUNT --export=ALL,CMD="bash harness/gpu/convert_weights.sh <container> <out> --warm" harness/slurm/l0_cpu.sbatch
set -uo pipefail
: "${CMD:?}"
echo "node=$(hostname) job=$SLURM_JOB_ID start=$(date -u +%FT%TZ) cmd=$CMD"
echo "host compilers: gcc=$(command -v gcc || echo none) cc=$(command -v cc || echo none) g++=$(command -v g++ || echo none) clang=$(command -v clang || echo none)"
gcc --version 2>&1 | head -1
cd "$SLURM_SUBMIT_DIR"
/usr/bin/time -v bash -c "$CMD"; RC=$?
echo "exit=$RC end=$(date -u +%FT%TZ)"
exit $RC
