#!/bin/bash
#SBATCH -J hp11-fullsets
#SBATCH -p berzelius-cpu
#SBATCH -c 6
#SBATCH -t 02:00:00
# Slot 11: successor-set bound with sets built from the WHOLE token stream (valid constraints for the
# file), orders 1..3, plus the size of the order-k set table as side information.
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
E=$HP_WORK/wt/11/harness/explore11; R=$HP_WORK/runs/11; P=$HP_WORK/pkg/neif2-c40
PY=$HP_WORK/venvs/train-env/.venv/bin/python; U=$HP_WORK/upstream/cmix-neif-2.0
W=/scratch/local/hp11-$SLURM_JOB_ID; mkdir -p "$W/t20"; trap 'rm -rf "$W"' EXIT
(cd "$U" && tar cf - --exclude=./.git .) | tar xf - -C "$W/t20"
cp "$E/row_mask_ce.cpp" "$W/"
run() { apptainer exec --cleanenv --no-home -B /proj -B "$W" "$HP_SIF" "$@"; }
FL="-O3 -m64 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none -fno-pie -fno-direct-access-external-data -fno-rtti -fvisibility=hidden -ffp-model=precise -ffp-contract=off -fno-math-errno -fno-threadsafe-statics -fno-exceptions -fno-unwind-tables -fno-asynchronous-unwind-tables -fdata-sections -ffunction-sections -Wno-unused-variable -DSEED=923 -DUPDATE_LIMIT=3000 -DNDEBUG -fno-c++-static-destructors"
SRC="src/tf1/opt/model_opt.cpp src/tf1/opt/arena_build.cpp src/tf1/opt/attn.cpp src/tf1/opt/glue.cpp src/tf1/opt/kda.cpp src/tf1/opt/qmat_dense.cpp src/tf1/opt/qmat_sparse.cpp src/tf1/kernels.cpp src/tf1/weights_io.cpp src/tf1/weights_io_compressed.cpp"
(cd $W/t20 && run clang++-18 $FL -no-pie -I. $W/row_mask_ce.cpp $SRC -o $R/row_mask_ce2) || exit 1
$PY -I - <<PYEOF
import numpy as np, re
src=open('$U/src/vocab_frozen.h').read()
bm=[int(x,16) for x in re.search(r'kBitmap\[32\] = \{([^}]*)\}',src).group(1).split(',')]
ins=np.array([(bm[v>>3]>>(v&7))&1 for v in range(256)],bool); bmap=(np.cumsum(ins)-1).astype(np.uint8)
s=np.fromfile('$HP_WORK/runs/03-anatomy/bed/censpruef_strom.bin',np.uint8)[13023914:]
assert ins[s].all()
bmap[s].tofile('$W/tok_full.u8'); print('tokens', len(s))
PYEOF
$PY -I $E/row_fixture11.py $U $P/pkg $P/priors $W/fx.bin --docs 150 --cap 8192 --seed 1 | tail -1
S20=$U/weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
for k in 2 3 4; do
  run $R/row_mask_ce2 $S20 $W/fx.bin $W/fx.bin.ziel.i32 $R/c40.mask.u8 $R/c40.allow.u8 $R/c40.forced.i8 2500000 -1 $W/tok_full.u8 $k > $R/fullsets_k$k.txt 2>&1 &
done
wait
for k in 2 3 4; do

  grep -h "TABLE\|GAIN\|EMPIRICAL" $R/fullsets_k$k.txt
done
