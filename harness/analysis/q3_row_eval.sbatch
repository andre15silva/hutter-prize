#!/bin/bash
#SBATCH -J hp03-roweval
#SBATCH -p berzelius-cpu
#SBATCH -c 12
#SBATCH -t 03:00:00
# Faithful CPU evaluation of weight containers: the entry's own inference engine replays fed rows
# of a training package (true PPMd priors, side channels, inserted rows) and scores the primary
# head (harness/analysis/row_ce.cpp, row_fixture.py).
#   sbatch q3_row_eval.sbatch [package tag = neif2-c40] [docs = 300] [cap = 8192]
# Evaluates every candidate of $HP_WORK/runs/03-candidates/MANIFEST.tsv with the 2.0 engine,
# the shipped 3.1 container with the 3.1 engine, and the shipped 2.0 weights with the tail of
# the previous document fed in front of each document (256 / 2048 rows).
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
TAG=${1:-neif2-c40}; NDOCS=${2:-300}; CAP=${3:-8192}
A=$HP_WORK/wt/03-anatomy/harness/analysis
R=$HP_WORK/runs/03-anatomy
C=$HP_WORK/runs/03-candidates
P=$HP_WORK/pkg/$TAG
PY=$HP_WORK/venvs/train-env/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=/scratch/local/hp03-$SLURM_JOB_ID; mkdir -p "$W/t31" "$W/t20" "$W/tmp" "$R/q2/bin"
trap 'rm -rf "$W"' EXIT
for t in 31:cmix-neif-3.1 20:cmix-neif-2.0; do
  (cd "$HP_WORK/upstream/${t#*:}" && tar cf - --exclude=./.git .) | tar xf - -C "$W/t${t%%:*}"
done
cp "$A/row_ce.cpp" "$W/row_ce.cpp"
cat > "$W/build.sh" <<'EOS'
set -uo pipefail
W=$1; R=$2
FL="-O3 -m64 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none -fno-pie -fno-direct-access-external-data -fno-rtti -fvisibility=hidden -ffp-model=precise -ffp-contract=off -fno-math-errno -fno-threadsafe-statics -fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables -fdata-sections -ffunction-sections -Wno-unused-variable -DSEED=923 -DUPDATE_LIMIT=3000 -DNDEBUG -fno-c++-static-destructors"
SRC="src/tf1/opt/model_opt.cpp src/tf1/opt/arena_build.cpp src/tf1/opt/attn.cpp src/tf1/opt/glue.cpp src/tf1/opt/kda.cpp src/tf1/opt/qmat_dense.cpp src/tf1/opt/qmat_sparse.cpp src/tf1/kernels.cpp src/tf1/weights_io.cpp src/tf1/weights_io_compressed.cpp"
cd $W/t31 && clang++-18 $FL -DNEIF_TF1_WC5=1 -no-pie -I. $W/row_ce.cpp $SRC -o $R/q2/bin/row_ce_31 2>&1 | grep -i 'error' | head
cd $W/t20 && sed -i 's/if (h != 0xaec368ac6a568632ULL)/if (false)/' src/tf1/weights_io_compressed.cpp \
  && clang++-18 $FL -no-pie -I. $W/row_ce.cpp $SRC -o $R/q2/bin/row_ce_20 2>&1 | grep -i 'error' | head
ls -la $R/q2/bin/row_ce_20 $R/q2/bin/row_ce_31
EOS
run() { apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" "$@"; }
run bash "$W/build.sh" "$W" "$R" || exit 1
FX=$W/fx_${TAG}_${NDOCS}x${CAP}.bin
$PY -I $A/row_fixture.py $HP_WORK/upstream/cmix-neif-2.0 $P/pkg $P/priors $FX --docs $NDOCS --cap $CAP --seed 1 || exit 1
cp $FX.docs.tsv $C/row_eval_${TAG}_${NDOCS}x${CAP}.docs.tsv
for pre in 256 2048; do
  $PY -I $A/row_fixture.py $HP_WORK/upstream/cmix-neif-2.0 $P/pkg $P/priors $W/fx_pre$pre.bin --docs $NDOCS --cap $CAP --seed 1 --prefix $pre | tail -1
done
OUT=$C/row_eval_${TAG}_${NDOCS}x${CAP}.txt
: > $OUT.tmp
export -f run; export HP_SIF R FX W
S20=$HP_WORK/upstream/cmix-neif-2.0/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
S31=$HP_WORK/upstream/cmix-neif-3.1/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
{
  tail -n +2 $C/MANIFEST.tsv | cut -f1,6 | while IFS=$'\t' read -r id path; do echo "$id 20 $path $FX"; done
  echo "shipped-2.0 20 $S20 $FX"
  echo "shipped-3.1 31 $S31 $FX"
  echo "shipped-2.0-prefix256 20 $S20 $W/fx_pre256.bin"
  echo "shipped-2.0-prefix2048 20 $S20 $W/fx_pre2048.bin"
} > $W/jobs
xargs -P 12 -L 1 bash -c 'o=$(run $R/q2/bin/row_ce_$1 $2 $3 2>&1 | tail -1); echo "$0 engine=$1 $o"' < $W/jobs >> $OUT.tmp
sort $OUT.tmp > $OUT; rm -f $OUT.tmp
sed -e 's/RESULT weights=[^ ]* fixture=[^ ]* //' $OUT
