#!/bin/bash
#SBATCH -J hp03-tools
#SBATCH -p berzelius-cpu
#SBATCH -c 4
#SBATCH -t 01:00:00
# Builds, from node-local copies of the read-only upstream clones, the tools of slot 03 that
# must read containers other than the shipped ones:
#   bin/tf1_np_codec_31x  3.1 container tool with the fingerprint check off (-DNEIF_TF1_WC5=1)
#   bin/stream_ce_20      harness/analysis/stream_ce.cpp on the 2.0 engine; the fingerprint test
#                         of load_compressed() is disabled in the scratch copy (one sed line)
#   bin/stream_ce_31      the same tool on the 3.1 engine (-DNEIF_TF1_WC5=1)
# and reruns the 3.1 "qat-snap" on the decoded 2.0 tensors with its read-back check.
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
A=$HP_WORK/wt/03-anatomy/harness/analysis
R=$HP_WORK/runs/03-anatomy/q2; mkdir -p "$R/bin"
W=/scratch/local/hp03-$SLURM_JOB_ID; mkdir -p "$W/t31" "$W/t20" "$W/tmp"
trap 'rm -rf "$W"' EXIT
for t in 31:cmix-neif-3.1 20:cmix-neif-2.0; do
  (cd "$HP_WORK/upstream/${t#*:}" && tar cf - --exclude=./.git .) | tar xf - -C "$W/t${t%%:*}"
done
cp "$A/stream_ce.cpp" "$W/stream_ce.cpp"
cat > "$W/run.sh" <<'EOS'
set -uo pipefail
W=$1; R=$2; Q1=$3
FL="-O3 -m64 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none -fno-pie -fno-direct-access-external-data -fno-rtti -fvisibility=hidden -ffp-model=precise -ffp-contract=off -fno-math-errno -fno-threadsafe-statics -fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables -fdata-sections -ffunction-sections -Wno-unused-variable -DSEED=923 -DUPDATE_LIMIT=3000 -DNDEBUG -fno-c++-static-destructors"
SRC="src/tf1/opt/model_opt.cpp src/tf1/opt/arena_build.cpp src/tf1/opt/attn.cpp src/tf1/opt/glue.cpp src/tf1/opt/kda.cpp src/tf1/opt/qmat_dense.cpp src/tf1/opt/qmat_sparse.cpp src/tf1/kernels.cpp src/tf1/weights_io.cpp src/tf1/weights_io_compressed.cpp"
cd $W/t31 && g++ -O2 -std=c++17 -fopenmp -DNEIF_TF1_WC4=1 -DNEIF_TF1_WC5=1 -DNEIF_TF1_WC5K=1 -DNEIF_TF1_QMIX=1 -DNEIF_TF1_NP2=1 -I. \
  training/tf/3_train/export/np2/tf1_np_codec.cpp -o $R/bin/tf1_np_codec_31x 2>&1 | tail -5
cd $W/t31 && clang++-18 $FL -DNEIF_TF1_WC5=1 -no-pie -I. $W/stream_ce.cpp $SRC -o $R/bin/stream_ce_31 2>&1 | grep -v warning | tail -5
cd $W/t20 && grep -c 'if (h != 0xaec368ac6a568632ULL)' src/tf1/weights_io_compressed.cpp \
  && sed -i 's/if (h != 0xaec368ac6a568632ULL)/if (false)/' src/tf1/weights_io_compressed.cpp \
  && clang++-18 $FL -no-pie -I. $W/stream_ce.cpp $SRC -o $R/bin/stream_ce_20 2>&1 | grep -v warning | tail -5
ls -la $R/bin
echo "== qat-snap (defaults) on the decoded 2.0 tensors, fingerprint check off"
rm -f $R/c31_from20.c5 $R/c31_from20.raw
( time $R/bin/tf1_np_codec_31x qat-snap $Q1/decoded.raw $R/c31_from20.c5 ) 2>&1 | tail -6
ls -l $R/c31_from20.c5 && sha256sum $R/c31_from20.c5 && $R/bin/tf1_np_codec_31x dump $R/c31_from20.c5 $R/c31_from20.raw && sha256sum $R/c31_from20.raw
echo "== dump of the shipped 3.1 container with this build"
$R/bin/tf1_np_codec_31x dump $W/t31/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5 $W/c31.raw && sha256sum $W/c31.raw $R/c31_shipped.raw
EOS
apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 --env OMP_NUM_THREADS=4 -B /proj -B "$W" -B "$W/tmp:/tmp" --pwd "$W" \
  "$HP_SIF" bash "$W/run.sh" "$W" "$R" "$HP_WORK/runs/03-anatomy/q1"
