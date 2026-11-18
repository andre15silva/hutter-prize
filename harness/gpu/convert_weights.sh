#!/bin/bash
# convert_weights.sh <container | raw tensor file> <out dir> [--warm]
# Weight container (NP2/NP/v3/v4/v5) or decoded raw tensor file (FX2TFW01) -> <out>/strict.tch (the fp32-phase
# state = deployed numerics: int4 weight rows, int8 activations), <out>/qrow.npz (qmax per weight row as found
# in the integers), <out>/conv.json (report with the integer check); with --warm also <out>/warm_bf16.tch
# (the same dequantized weights as a bf16-phase state, the start of a bf16 run).  CPU, a few minutes, ~3 GB.
# The architecture is upstream's chain/00_start_arch.json plus window_size 2048 (as chain/07_fp32.json).
set -euo pipefail
source "$(dirname "$0")/train_env.sh"
IN="${1:?container}"; OUT="${2:?out dir}"; WARM="${3:-}"
mkdir -p "$OUT"
hp_train_env /nonexistent      # the model shape depends on TFT_GEOMETRY / PK_*; no package is read
"$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$HP_T3/chain/00_start_arch.json" "$OUT/arch.json" 'c["overrides"]["window_size"]=2048'
T0=$(date +%s)
CUDA_VISIBLE_DEVICES= "$HP_PY" "$HP_GPU_DIR/weights_to_tch.py" --container "$IN" --cfg "$OUT/arch.json" \
  --strict "$OUT/strict.tch.tmp" --qrow "$OUT/qrow.npz" --report "$OUT/conv.json" \
  ${WARM:+--warm "$OUT/warm_bf16.tch.tmp"}
grep -q '"mismatch": 0' "$OUT/conv.json" || { echo "convert_weights: integer check failed" >&2; exit 1; }
mv "$OUT/strict.tch.tmp" "$OUT/strict.tch"
[ -n "$WARM" ] && mv "$OUT/warm_bf16.tch.tmp" "$OUT/warm_bf16.tch"
stat -c%s "$IN" > "$OUT/container_bytes"
sha256sum < "$IN" | cut -c1-64 > "$OUT/container_sha256"
echo "convert_weights: $IN -> $OUT in $(( $(date +%s) - T0 )) s"
