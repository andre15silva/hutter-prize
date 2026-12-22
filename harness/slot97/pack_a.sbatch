#!/bin/bash
#SBATCH -J hp-97-packa
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 1
#SBATCH -t 03:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/97-crumbs/logs/%x-%j.out
# Slot 97 (a): recode an NP2 container with Lanning's chained row-predicted rANS (488c3b2 tools) and check the
# exact round trip twice: Python (chain_weights.py rebuilds the NP2 file byte for byte) and native (our loader,
# compiled once for NP2 and once with -DHP97_RANS=1, dumps all 597 tensors; the dumps must be identical).
#   sbatch -A $HP_ACCOUNT --export=ALL,IN=<container.np2.c5>,OUT=<dir> pack_a.sbatch
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
: "${IN:?}" "${OUT:?}"
WT=$HP_WORK/wt/97
L=$WT/harness/slot97/lanning
mkdir -p "$OUT/bin"
PY=$HP_WORK/venvs/train-env/.venv/bin/python
APP=(apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 --env NEIF_ROOT=$WT/compressor -B /proj "$HP_SIF")
fnv() { python3 -I -c '
import sys
h = 14695981039346656037
for b in open(sys.argv[1], "rb").read():
    h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
print("0x%016xULL" % h)' "$1"; }
cd "$OUT"
"${APP[@]}" g++ -O3 -std=c++17 "$L/adaptive_matrix.cpp" -o bin/matrix
"${APP[@]}" g++ -O3 -std=c++17 "$L/chain_matrix.cpp" -o bin/chain-matrix
cp -f "$IN" np2.c5
rm -f framed.c5 hybrid.c5
T0=$(date +%s)
"${APP[@]}" $PY "$L/hybrid_weights.py" pack np2.c5 framed.c5 --matrix-model adaptive --matrix-tool bin/matrix > framed.json
T1=$(date +%s)
"${APP[@]}" $PY "$L/chain_weights.py" np2.c5 framed.c5 bin/matrix bin/chain-matrix hybrid.c5 > hybrid.json
T2=$(date +%s)
F0=$(fnv np2.c5); F1=$(fnv hybrid.c5)
S=$WT/compressor/src/tf1
CXX="clang++-18 -std=c++17 -O2 -fno-exceptions -fno-rtti -march=x86-64-v3 -w -DNDEBUG -I$S"
"${APP[@]}" $CXX -DFX_WEIGHTS_FNV=$F0 "$L/dump_weights.cpp" "$S/weights_io_compressed.cpp" -o bin/dump-np2
"${APP[@]}" $CXX -DHP97_RANS=1 -DFX_WEIGHTS_FNV=$F1 "$L/dump_weights.cpp" "$S/weights_io_compressed.cpp" -o bin/dump-rans
"${APP[@]}" bash -c 'cp np2.c5 weights.c5 && ./bin/dump-np2 weights.c5 > dump-np2.bin; echo rc=$?' > dump-np2.rc
"${APP[@]}" bash -c 'cp hybrid.c5 weights.c5 && ./bin/dump-rans weights.c5 > dump-rans.bin; echo rc=$?' > dump-rans.rc
rm -f weights.c5
{
  echo "job=$SLURM_JOB_ID"; echo "in=$IN"
  echo "np2_bytes=$(stat -c %s np2.c5)"; echo "np2_sha256=$(sha256sum np2.c5 | cut -d' ' -f1)"; echo "np2_fnv=$F0"
  echo "framed_bytes=$(stat -c %s framed.c5)"
  echo "hybrid_bytes=$(stat -c %s hybrid.c5)"; echo "hybrid_sha256=$(sha256sum hybrid.c5 | cut -d' ' -f1)"; echo "hybrid_fnv=$F1"
  echo "delta_per_copy=$(( $(stat -c %s hybrid.c5) - $(stat -c %s np2.c5) ))"
  echo "pack_s=$((T1 - T0))"; echo "chain_s=$((T2 - T1))"
  echo "dump_np2_$(cat dump-np2.rc) sha256=$(sha256sum dump-np2.bin | cut -d' ' -f1) bytes=$(stat -c %s dump-np2.bin)"
  echo "dump_rans_$(cat dump-rans.rc) sha256=$(sha256sum dump-rans.bin | cut -d' ' -f1) bytes=$(stat -c %s dump-rans.bin)"
  cmp -s dump-np2.bin dump-rans.bin && echo "native_tensor_roundtrip=EXACT" || echo "native_tensor_roundtrip=DIFFERENT"
} > result.env
cat result.env
rm -f dump-np2.bin dump-rans.bin
