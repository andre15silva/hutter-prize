#!/bin/bash
#SBATCH -J hp-43arms
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -t 06:00:00
#SBATCH -o logs/%x-%j.out
# Slot 43: run replay arms in parallel, one process per line of ARMS_FILE ("<name> <replay args...>").
# Each process: replay dir=$DUMP out=$OUT/<name> <args>.  Memory: ~3-6 GB per release-geometry arm (2 cores' worth).
#   sbatch -A $HP_ACCOUNT -c <2 x arms> --export=ALL,ARMS_FILE=...,OUT=... arms.sbatch
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${ARMS_FILE:?}" "${OUT:?}"
DUMP="${DUMP:-$HP_RUNS/43-replay/dump}"
BIN="${BIN:-$HP_WORK/wt/43/harness/slot43}"
mkdir -p "$OUT"
cp "$BIN/replay" "$OUT/replay.bin.$SLURM_JOB_ID"
while read -r name args; do
  [ -z "$name" ] && continue; [[ "$name" == \#* ]] && continue
  ( apptainer exec --cleanenv --no-home -B /proj "$HP_SIF" /usr/bin/time -v "$OUT/replay.bin.$SLURM_JOB_ID" \
      dir="$DUMP" out="$OUT/$name" $args > "$OUT/$name.log" 2>&1; echo "$name exit $?" ) &
done < "$ARMS_FILE"
wait
echo done
