#!/bin/bash
#SBATCH -J hp-49-bench
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 01:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/49-gln-sparse/logs/%x-%j.out
# Slot 49: sparse-wide MLP kernel timing on one pinned core (one hardware thread of one physical core).
#   sbatch -A $HP_ACCOUNT harness/sparse49/bench49.sbatch     (TOKENS, THRASH="0 256 1024 4096", CFGS)
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
WT=$HP_WORK/wt/49
D=$HP_WORK/runs/29/dump_18423234
OUT=$HP_RUNS/49-gln-sparse/bench/$SLURM_JOB_ID; mkdir -p "$OUT"
TOKENS="${TOKENS:-2048}"; THRASH="${THRASH:-0 256 1024 4096}"; CFGS="${CFGS:-C0+C1+C2+C2n+C3+C4}"
CPU=$(taskset -cp $$ | sed 's/.*: //' | cut -d, -f1 | cut -d- -f1)
{ echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "cpu_model=$(lscpu | sed -n 's/^Model name: *//p')";
  echo "pinned_cpu=$CPU"; echo "bench_sha256=$(sha256sum $WT/harness/sparse49/bench49 | cut -d' ' -f1)";
  echo "src_git=$(git -C $WT rev-parse HEAD)"; echo "tokens=$TOKENS"; echo "cfgs=$CFGS"; } > "$OUT/run.env"
cp $D/arena.bin /scratch/local/arena.bin
for th in $THRASH; do
  taskset -c "$CPU" apptainer exec --cleanenv --no-home -B /proj -B /scratch/local "$HP_SIF" \
    $WT/harness/sparse49/bench49 /scratch/local/arena.bin $D/mlp.bin "$TOKENS" "$th" "$CFGS" \
    > "$OUT/thrash_$th.tsv" 2> "$OUT/thrash_$th.err"
  echo "== thrash $th KiB/token"; cat "$OUT/thrash_$th.err" "$OUT/thrash_$th.tsv"
done
