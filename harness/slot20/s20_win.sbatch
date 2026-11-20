#!/bin/bash
#SBATCH -J hp20-win
#SBATCH -p berzelius-cpu
#SBATCH -c 16
#SBATCH -t 02:00:00
# Slot 20: per-layer attention-window screen of the shipped 2.0 weights on the faithful CPU row
# screen (slot 03's row_ce fixture: 300 C40 docs, first 8192 fed rows, seed 1), no retraining.
#   sbatch s20_win.sbatch [arms file]
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
S=$HP_WORK/wt/20/harness/slot20
A=/proj/assert-berzelius/users/x_andaf/hutter-prize/harness/analysis
R=$HP_WORK/runs/20-reach; mkdir -p $R
ARMS=${1:-$S/arms.txt}; AW=${2:-2048}
P=$HP_WORK/pkg/neif2-c40
PY=$HP_WORK/venvs/train-env/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=/scratch/local/hp20-$SLURM_JOB_ID; mkdir -p "$W/t20"
trap 'rm -rf "$W"' EXIT
(cd "$HP_WORK/upstream/cmix-neif-2.0" && tar cf - --exclude=./.git .) | tar xf - -C "$W/t20"
python3 $S/patch_engine.py $W/t20/src/tf1/opt/model_opt.cpp || exit 1
if [ $AW != 2048 ]; then
  sed -i "s/constexpr int ATTN_WIN = 2048;/constexpr int ATTN_WIN = $AW;/" $W/t20/src/tf1/opt/attn.h
  sed -i 's/const int32_t want\[11\] = {V, D, NL, DH, NH, DMLP, ATTN_WIN,/const int32_t want[11] = {V, D, NL, DH, NH, DMLP, 2048,/' $W/t20/src/tf1/opt/arena_build.cpp
  grep -n 'ATTN_WIN =' $W/t20/src/tf1/opt/attn.h; grep -n 'DMLP, 2048' $W/t20/src/tf1/opt/arena_build.cpp || exit 1
fi
cp $S/row_win.cpp $W/row_win.cpp
cat > "$W/build.sh" <<'EOS'
set -uo pipefail
W=$1
FL="-O3 -m64 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none -fno-pie -fno-direct-access-external-data -fno-rtti -fvisibility=hidden -ffp-model=precise -ffp-contract=off -fno-math-errno -fno-threadsafe-statics -fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables -fdata-sections -ffunction-sections -Wno-unused-variable -DSEED=923 -DUPDATE_LIMIT=3000 -DNDEBUG -fno-c++-static-destructors"
SRC="src/tf1/opt/model_opt.cpp src/tf1/opt/arena_build.cpp src/tf1/opt/attn.cpp src/tf1/opt/glue.cpp src/tf1/opt/kda.cpp src/tf1/opt/qmat_dense.cpp src/tf1/opt/qmat_sparse.cpp src/tf1/kernels.cpp src/tf1/weights_io.cpp src/tf1/weights_io_compressed.cpp"
cd $W/t20 && sed -i 's/if (h != 0xaec368ac6a568632ULL)/if (false)/' src/tf1/weights_io_compressed.cpp \
  && clang++-18 $FL -no-pie -I. $W/row_win.cpp $SRC -o $W/row_win 2>&1 | grep -i 'error' | head
ls -la $W/row_win
EOS
run() { apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" "$@"; }
run bash "$W/build.sh" "$W" || exit 1
cp $W/row_win $R/row_win_$AW
FX=$R/fx_c40_300x8192.bin
[ -s $FX ] || $PY -I $A/row_fixture.py $HP_WORK/upstream/cmix-neif-2.0 $P/pkg $P/priors $FX --docs 300 --cap 8192 --seed 1 || exit 1
WT=$HP_WORK/upstream/cmix-neif-2.0/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
OUT=$R/win_${AW}_$SLURM_JOB_ID.txt
export -f run; export HP_SIF W WT FX
{
  echo "orig $HP_WORK/runs/03-anatomy/q2/bin/row_ce_20"
  grep -v '^#' $ARMS | sed '/^$/d' | while read -r w; do echo "$w $W/row_win"; done
} > $W/jobs
cat $W/jobs
xargs -P $SLURM_CPUS_PER_TASK -L 1 bash -c 'if [ "$0" = orig ]; then o=$(run $1 $WT $FX 2>&1 | tail -1); else o=$(APPTAINERENV_TF_WINS=$0 run $1 $WT $FX 2>&1 | tail -1); fi; echo "$0 $o"' < $W/jobs > $OUT.tmp
sort $OUT.tmp > $OUT; rm -f $OUT.tmp
cat $OUT
