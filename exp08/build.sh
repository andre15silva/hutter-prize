#!/bin/bash
set -e
cd /proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/08/exp08
C=../compressor
FL="-O3 -m64 -std=c++17 -march=x86-64-v3 -mtune=znver2 -mrecip=none -fno-pie -fno-rtti -ffp-model=precise -ffp-contract=off -fno-math-errno -fno-exceptions -DSEED=923 -DUPDATE_LIMIT=3000 -DNDEBUG -Wno-unused-variable $EXTRA"
OBJ=${OBJ:-obj}; mkdir -p $OBJ
for s in tf1/weights_io tf1/weights_io_compressed tf1/kernels tf1/opt/arena_build tf1/opt/attn tf1/opt/glue tf1/opt/kda tf1/opt/qmat_dense tf1/opt/qmat_sparse tf1/opt/model_opt; do
  clang++-18 $FL -c $C/src/$s.cpp -o $OBJ/$(basename $s).o &
done
wait
clang++-18 $FL -c ${MAIN:-bench_block}.cpp -o $OBJ/${MAIN:-bench_block}.o
clang++-18 -fuse-ld=lld-18 -no-pie $OBJ/*.o -o ${OUT:-bench_block} 2>&1 | head -40
