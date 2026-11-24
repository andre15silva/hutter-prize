#!/bin/bash
# tch_to_container.sh <model.tch> <out dir> [<mixed qmax npz>]
#
# A trainer state of the quantised phases (upstream rx7r "qat" or rx3a "fp32": float weights, per-row
# *.quantize_weight.scale, activation scales, optional .qrow buffers) -> the deployed NP2 weight container, with
# upstream's own export chain (reproduce.sh st_export) on CPU, then the NP2 writer with the shipped options:
#   1. prep.py                 per-row qmax (npz arg > .qrow in the state > none), export cfg = chain/08_export.json
#   2. export_v3_ar.py         state -> reference weight file (FX2TFW01: int8 q + bf16 row scales, bf16 activation
#                              scales, raw f32 tensors, rope.*, config.*), EXPORT_DEVICE=cpu
#   3. rope_fix.py             rope.sin/cos := the CUDA table of inv_freq (what a CUDA export writes)
#   4. export4/export.sh       bf16 rounding of raw f32, v3, dead MLP neurons, zero collapsed rows (log2|s| < -20), v4
#   5. convert_container_v5.py v4 -> v5
#   6. np2w.py np (slot 46)    v5 -> NP2 (np2_kfix + ENC_INT5W for +-15 tensors; NP2_WRITER=np2_kfix.py for the old writer) "k fw np2 dead" (upstream np2_container.py with K capped at len(B)-2;
#                              byte-identical to upstream whenever upstream works, job 18375302)
#   7. np2_container.py read   container -> <out>/raw.bin (the decoded container tensors, file order)
# Outputs: <out>/container.np2.c5, <out>/raw.bin, <out>/work/ (intermediates), and a line
#   CONTAINER <bytes> <sha256>
# CPU only, single-threaded Python, ~4 GB RAM.  Needs the training env (train_env.sh: HP_T3, TFT_TREE, HP_PY);
# EXPORT_PKG = package dir for the manifest (default $HP_WORK/pkg/neif2-full/pkg; does not affect the container).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN="${1:?usage: tch_to_container.sh <model.tch> <out dir> [<mixed qmax npz>]}"
OUT="${2:?out dir}"
NPZ="${3:-}"
source "${HP_GPU_DIR:-$HERE/../..}/train_env.sh"
# the model shape depends on TFT_GEOMETRY / PK_*; the exporter's manifest (<ref>.json: arm list, prior0 sha, vocab
# bitmap) reads only the small files dump-meta.json, z3-prior0.float16, vocab-bitmap.u8 of the package
hp_train_env "${EXPORT_PKG:-$HP_WORK/pkg/neif2-full/pkg}"
export CUDA_VISIBLE_DEVICES= EXPORT_DEVICE=cpu
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
W="$OUT/work"
mkdir -p "$W/raw" "$W/c4"
t() { echo "$(date -u '+%T') $*"; }
T0=$(date +%s)

t "1/7 prep"
"$HP_PY" "$HERE/prep.py" "$IN" "$W" "$NPZ"

t "2/7 export_v3_ar.py (cpu)"
( cd "$HP_T3/export" && "$HP_PY" export_v3_ar.py "$W/cfg.json" "$W/model.tch" "$W/raw" )
REF="$W/raw/weights-poc8m_w2048.bin"
[ -s "$REF" ] || { echo "tch_to_container: no $REF" >&2; exit 1; }

t "3/7 rope tables"
"$HP_PY" "$HERE/rope_fix.py" "$REF"

t "4/7 export4/export.sh"
TREE="$TFT_TREE" PYTHON="$HP_PY" bash "$HP_T3/export/export4/export.sh" "$REF" "$W/c4"

t "5/7 v5"
"$HP_PY" "$HP_T3/export/export4/convert_container_v5.py" "$W/c4/weights-poc8m_w2048_pruned_v4.c4" "$W/v5.c5"

t "6/7 NP2"
rm -f "$OUT/container.np2.c5"
"$HP_PY" -I "$HERE/${NP2_WRITER:-np2w.py}" np "$W/v5.c5" "$OUT/container.np2.c5" k fw np2 dead

t "7/7 decode"
"$HP_PY" -I "$HERE/np2w.py" read "$OUT/container.np2.c5" "$OUT/raw.bin"

( cd "$W" && sha256sum raw/weights-poc8m_w2048.bin c4/*.c3 c4/*.c4 v5.c5 ) > "$W/sha256.txt"
B=$(stat -c%s "$OUT/container.np2.c5")
S=$(sha256sum < "$OUT/container.np2.c5" | cut -c1-64)
echo "$B $S" > "$OUT/container.txt"
t "done in $(( $(date +%s) - T0 )) s"
echo "CONTAINER $B $S"
