#!/bin/bash
#SBATCH -J hp03-fork31
#SBATCH -p berzelius-cpu
#SBATCH -c 4
#SBATCH -t 01:30:00
# Q2: build the cmix-neif-3.1 container tool and its eval_ce benchmark from read-only copies of
# the upstream clones (on node-local disk, nothing is written into $HP_WORK/upstream), then
#   1. dump the shipped 3.1 container to raw tensors,
#   2. rerun its "qat-snap" on the decoded tensors of the shipped 2.0 container and compare the
#      output with the shipped 3.1 container,
#   3. run eval_ce (the 3.1 author's CPU cross-entropy check, raw text of prof_input/, fixed
#      order-0 prior, no PPMd/match inputs) with the 2.0 engine + 2.0 weights and with the 3.1
#      engine + 3.1 weights.
# Needs $HP_WORK/runs/03-anatomy/q1/decoded.raw (np2_ledger.py).
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
R=$HP_WORK/runs/03-anatomy/q2; mkdir -p "$R/bin"
W=/scratch/local/hp03-$SLURM_JOB_ID; mkdir -p "$W/t31" "$W/t20" "$W/tmp"
trap 'rm -rf "$W"' EXIT
for t in 31:cmix-neif-3.1 20:cmix-neif-2.0; do
  (cd "$HP_WORK/upstream/${t#*:}" && tar cf - --exclude=./.git .) | tar xf - -C "$W/t${t%%:*}"
done
cat > "$W/run.sh" <<'EOS'
set -uo pipefail
W=$1; R=$2; Q1=$3
FL="-O3 -m64 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none -fno-pie -fno-direct-access-external-data -fno-rtti -fvisibility=hidden -ffp-model=precise -ffp-contract=off -fno-math-errno -fno-threadsafe-statics -fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables -fdata-sections -ffunction-sections -Wno-unused-variable -DSEED=923 -DUPDATE_LIMIT=3000 -DNDEBUG -fno-c++-static-destructors"
SRC="src/tf1/opt/model_opt.cpp src/tf1/opt/arena_build.cpp src/tf1/opt/attn.cpp src/tf1/opt/glue.cpp src/tf1/opt/kda.cpp src/tf1/opt/qmat_dense.cpp src/tf1/opt/qmat_sparse.cpp src/tf1/kernels.cpp src/tf1/weights_io.cpp src/tf1/weights_io_compressed.cpp"
echo "== build tf1_np_codec (3.1)"
cd $W/t31 && g++ -O2 -std=c++17 -fopenmp -I. training/tf/3_train/export/np2/tf1_np_codec.cpp -o $R/bin/tf1_np_codec_31 2>&1 | tail -20
echo "== build eval_ce (3.1 engine)"
cd $W/t31 && clang++-18 $FL -no-pie -I. tools_src/eval_ce.cpp $SRC -o $R/bin/eval_ce_31 2>&1 | tail -20
echo "== build eval_ce (2.0 engine, the same eval_ce.cpp)"
cd $W/t20 && clang++-18 $FL -no-pie -I. $W/t31/tools_src/eval_ce.cpp $SRC -o $R/bin/eval_ce_20 2>&1 | tail -20
ls -la $R/bin
C31=$W/t31/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
C20=$W/t20/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
echo "== 1. dump the shipped 3.1 container"
$R/bin/tf1_np_codec_31 dump $C31 $R/c31_shipped.raw; sha256sum $R/c31_shipped.raw
echo "== 2a. qat-snap (defaults) on the decoded 2.0 tensors"
rm -f $R/c31_from20.c5
( time $R/bin/tf1_np_codec_31 qat-snap $Q1/decoded.raw $R/c31_from20.c5 ) 2>&1 | tail -8
ls -l $R/c31_from20.c5 && sha256sum $R/c31_from20.c5 $C31 && cmp $R/c31_from20.c5 $C31 && echo "qat-snap(2.0 weights) == shipped 3.1 container: BYTE-IDENTICAL"
echo "== 2b. qat-snap (defaults) on the dump of the shipped 3.1 container (idempotence)"
rm -f $R/c31_from31.c5
$R/bin/tf1_np_codec_31 qat-snap $R/c31_shipped.raw $R/c31_from31.c5 2>&1 | tail -3
ls -l $R/c31_from31.c5 && sha256sum $R/c31_from31.c5 && cmp $R/c31_from31.c5 $C31 && echo "qat-snap(3.1 weights) == shipped 3.1 container: BYTE-IDENTICAL"
[ -f $R/c31_from20.c5 ] && $R/bin/tf1_np_codec_31 dump $R/c31_from20.c5 $R/c31_from20.raw && sha256sum $R/c31_from20.raw
echo "== 3. eval_ce"
cd $W/t20 && ( time $R/bin/eval_ce_20 $C20 ) 2>&1 | tail -12
cd $W/t31 && ( time $R/bin/eval_ce_31 $C31 ) 2>&1 | tail -12
EOS
apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 --env OMP_NUM_THREADS=4 -B /proj -B "$W" -B "$W/tmp:/tmp" --pwd "$W" \
  "$HP_SIF" bash "$W/run.sh" "$W" "$R" "$HP_WORK/runs/03-anatomy/q1"
