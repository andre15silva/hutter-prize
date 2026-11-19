#!/bin/bash
#SBATCH -J hp11-mask
#SBATCH -p berzelius-cpu
#SBATCH -c 4
#SBATCH -t 02:00:00
# Slot 11: grammar-masked cross-entropy of the shipped transformer and of its PPMd prior on sampled
# documents of the c40 package (CPU, the entry's own engine).  See row_mask_ce.cpp.
#   sbatch mask_eval.sbatch [docs = 300] [max_rows = -1] [order k of the in-sample successor-set bound, 0 = off]
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
NDOCS=${1:-300}; MAXR=${2:--1}; EMPK=${3:-0}
E=$HP_WORK/wt/11/harness/explore11
R=$HP_WORK/runs/11
P=$HP_WORK/pkg/neif2-c40
PY=$HP_WORK/venvs/train-env/.venv/bin/python
U=$HP_WORK/upstream/cmix-neif-2.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=/scratch/local/hp11-$SLURM_JOB_ID; mkdir -p "$W/t20"
trap 'rm -rf "$W"' EXIT
(cd "$U" && tar cf - --exclude=./.git .) | tar xf - -C "$W/t20"
cp "$E/row_mask_ce.cpp" "$E/gram_mask.cpp" "$W/"
cat > "$W/build.sh" <<'EOS'
set -uo pipefail
W=$1; R=$2
FL="-O3 -m64 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none -fno-pie -fno-direct-access-external-data -fno-rtti -fvisibility=hidden -ffp-model=precise -ffp-contract=off -fno-math-errno -fno-threadsafe-statics -fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables -fdata-sections -ffunction-sections -Wno-unused-variable -DSEED=923 -DUPDATE_LIMIT=3000 -DNDEBUG -fno-c++-static-destructors"
SRC="src/tf1/opt/model_opt.cpp src/tf1/opt/arena_build.cpp src/tf1/opt/attn.cpp src/tf1/opt/glue.cpp src/tf1/opt/kda.cpp src/tf1/opt/qmat_dense.cpp src/tf1/opt/qmat_sparse.cpp src/tf1/kernels.cpp src/tf1/weights_io.cpp src/tf1/weights_io_compressed.cpp"
cd $W/t20 && clang++-18 $FL -no-pie -I. $W/row_mask_ce.cpp $SRC -o $R/row_mask_ce 2>&1 | grep -i 'error' | head
clang++-18 -O2 -std=c++17 -I. $W/gram_mask.cpp -o $R/gram_mask 2>&1 | grep -i error | head
ls -la $R/row_mask_ce $R/gram_mask
EOS
run() { apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" "$@"; }
run bash "$W/build.sh" "$W" "$R" || exit 1
NT=$(stat -c %s $P/pkg/ppmd-bytes.uint8)
(cd $U && run $R/gram_mask dictionary/english.dic $HP_WORK/runs/03-anatomy/bed/censpruef_strom.bin 13023914 $NT $R/c40) > $R/gram_c40.txt 2>/dev/null
head -2 $R/gram_c40.txt
for seed in 1 2 3; do
  $PY -I $E/row_fixture11.py $U $P/pkg $P/priors $W/fx$seed.bin --docs $NDOCS --cap 8192 --seed $seed | tail -1 &
done
wait
S20=$U/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
for seed in 1 2 3; do
  run $R/row_mask_ce $S20 $W/fx$seed.bin $W/fx$seed.bin.ziel.i32 $R/c40.mask.u8 $R/c40.allow.u8 $R/c40.forced.i8 2500000 $MAXR $P/pkg/ppmd-bytes.uint8 $EMPK > $R/mask_eval_s${seed}_${NDOCS}_k${EMPK}.txt 2>&1 &
done
wait
tail -n 3 $R/mask_eval_s*_${NDOCS}_k${EMPK}.txt
