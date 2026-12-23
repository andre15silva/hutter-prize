#!/bin/bash
#SBATCH -A berzelius-2026-371
#SBATCH -J hp107-check
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 8
#SBATCH -t 00:50:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/107-minscale/logs/%x-%j.out
# Slot 107 step 2: the engine with HP107_MINSCALE = 0..3 (row_ce of slot 62, built from this branch's compressor
# tree, b80w_fin container) vs slot 106's PyTorch evaluator (eval107.py: one document per batch, arms static / min /
# min restricted to the families of each engine variant) on the SAME whole documents.
#   sbatch [--export=ALL,TOKENS=40000,REV=HEAD] harness/slot107/check107.sbatch
# PERF=1 counts user instructions/cycles per engine (ms*.perf). MSLIST (engine variants, default "0 1 2 3"), ARMS (PyTorch arms; RE1..RE3 usable), an existing $R/fx.bin is reused.
# Out: $HP_RUNS/107-minscale/check/{docs.txt,torch.json,fx.bin,ms*.perdoc.tsv,ms*.rowbits.f32,ms*.result.txt}
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
WT=$HP_WORK/wt/107
A=$WT/harness/slot107
R=${OUTR:-$HP_RUNS/107-minscale/check}; mkdir -p $R/bin
TOKENS=${TOKENS:-40000}
REV=${REV:-HEAD}
B=$HP_RUNS/80-bundle/b80w_fin
CONT=$B/export/container.np2.c5
W=/scratch/local/hp107-$SLURM_JOB_ID; mkdir -p "$W/src"
trap 'rm -rf "$W"' EXIT
git -C $WT archive "$(git -C $WT rev-parse $REV)" compressor | tar x -C "$W/src"
echo "rev=$(git -C $WT rev-parse $REV)" > $R/rev.txt
cp $A/row_ce.cpp $W/row_ce.cpp
# 1. the engine variants (as slot 62's a19_engine.sbatch, + -DHP107_MINSCALE=k), built in parallel
cat > "$W/build.sh" <<'EOS'
set -uo pipefail
W=$1; R=$2; M=$3; FNV=$4
FL="-DFX_WEIGHTS_FNV=$FNV -O3 -m64 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none -fno-pie -fno-direct-access-external-data -fno-rtti -fvisibility=hidden -ffp-model=precise -ffp-contract=off -fno-math-errno -fno-threadsafe-statics -fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables -fdata-sections -ffunction-sections -Wno-unused-variable -DSEED=923 -DUPDATE_LIMIT=3000 -DNDEBUG -fno-c++-static-destructors"
SRC="src/tf1/opt/model_opt.cpp src/tf1/opt/arena_build.cpp src/tf1/opt/attn.cpp src/tf1/opt/glue.cpp src/tf1/opt/kda.cpp src/tf1/opt/qmat_dense.cpp src/tf1/opt/qmat_sparse.cpp src/tf1/kernels.cpp src/tf1/weights_io.cpp src/tf1/weights_io_compressed.cpp"
cd $W/src/compressor && clang++-18 $FL -DHP107_MINSCALE=$M -no-pie -I. $W/row_ce.cpp $SRC -o $R/bin/row_ce_ms$M 2>&1 | grep -i -A3 'error' | head -20
ls -la $R/bin/row_ce_ms$M
EOS
run() { apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" "$@"; }
FNV=$(python3 -I -c '
import sys
h = 14695981039346656037
for b in open(sys.argv[1], "rb").read():
    h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
print("0x%016xULL" % h)' $CONT)
echo "container=$CONT fnv=$FNV" >> $R/rev.txt
MSLIST=${MSLIST:-0 1 2 3}
for M in $MSLIST; do run bash "$W/build.sh" "$W" "$R" $M $FNV > $R/build_ms$M.log 2>&1 & done
# 2. PyTorch reference, one document per batch (writes the document list first); SKIP_TORCH=1 reuses it
[ "${SKIP_TORCH:-0}" = 1 ] || (
  source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/gpu/train_env.sh
  hp_train_env $HP_RUNS/s31/pkg
  export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
  cd $HP_T3/tree
  RE1='(mlp\.down|attention\.output_projection)\.quantize_activation'
  RE2='(mlp\.down|attention\.output_projection)\.quantize_activation|quantize_values'
  RE3='^(?!.*quantize_keys)'
  $HP_PY $A/eval107.py --cfg $B/export/work/cfg.json --state $B/train/milestones/e0001/model.tch \
    --qrow $HP_RUNS/04-qgap/full/arms/b80w/init/mixed_q7.npz --threads 4 --shards 10 --maxlen 8192 \
    --tokens $TOKENS --arms "${ARMS:-static;min@$RE1;min@$RE2;min@$RE3;min}" --docs-out $R/docs.txt --out $R/torch.json \
    2>&1 | grep --line-buffered -v -i -E "warning|raw_cnt"
) > $R/torch.log 2>&1 &
TPID=${!:-0}
# 3. fixture of the same documents (waits for the document list)
for i in $(seq 1 600); do [ -s $R/docs.txt ] && break; sleep 2; done
sleep 2
[ "${SKIP_TORCH:-0}" = 1 ] || [ -s $R/fx.bin ] || $HP_WORK/venvs/train-env/.venv/bin/python -I $A/row_fixture.py $HP_WORK/upstream/cmix-neif-2.0 \
  $HP_WORK/pkg/neif2-full/pkg $HP_WORK/pkg/neif2-full/priors $R/fx.bin --doclist $R/docs.txt --cap 8192 \
  > $R/fixture.log 2>&1 || { cat $R/fixture.log; }
wait $(jobs -p | grep -v "^$TPID$") 2>/dev/null
# 4. the engines on the fixture (concurrently, one core each)
for M in $MSLIST; do
  PF=""; [ "${PERF:-0}" = 1 ] && PF="perf stat -x, -e instructions:u,cycles:u -o $R/ms$M.perf --"
  ( /usr/bin/time -v $PF apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" env ROWBITS=$R/ms$M.rowbits.f32 \
      $R/bin/row_ce_ms$M $CONT $R/fx.bin $R/ms$M.perdoc.tsv > $R/ms$M.result.txt 2> $R/ms$M.time ) &
done
wait
cat $R/ms*.result.txt
tail -3 $R/torch.log
