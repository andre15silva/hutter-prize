#!/bin/bash
# stage_pkg.sh <package root> <destination dir> [copy|link]
#
# Makes the flat package directory the trainer reads (PK_DUMP_DIR = TFT_DATA_DIR): the package files of
# <root>/pkg plus <root>/priors/ppmd-probs.float16 in ONE directory, as upstream's build_package.sh does for
# its own checks (work/pkg_check). <root> is what harness/slurm/build_package.sbatch writes ($HP_WORK/pkg/<TAG>).
#   copy (default)  copies to <destination> (node-local disk or /dev/shm); large files in parallel streams;
#                   prints seconds and MB/s per large file, checks sizes
#   link            symbolic links (for CPU-side checks on the project file system)
# Writes <destination>/STAGED on success. Idempotent: an existing STAGED with the same root is accepted.
set -euo pipefail
ROOT="${1:?package root}"; DST="${2:?destination}"; MODE="${3:-copy}"
STREAMS="${STAGE_STREAMS:-8}"
SMALL="article-boundaries.int32 doc-last-ziel.int32 doc-rows.int64 title-lengths.int32 z3-prior0.float16 dump-meta.json kennzahlen.json vocab-bitmap.u8 zonenmaske.u8 seiten.tsv"
OPTIONAL="MANIFEST.json SHA256SUMS_klein"
BIG="pkg/zeilen.dump pkg/ppmd-bytes.uint8 priors/ppmd-probs.float16"
[ -e "$ROOT/DONE" ] || echo "stage_pkg: WARNING: $ROOT/DONE is missing (package build not finished or failed)" >&2
for f in $SMALL; do [ -s "$ROOT/pkg/$f" ] || { echo "stage_pkg: missing $ROOT/pkg/$f" >&2; exit 2; }; done
for f in $BIG; do [ -s "$ROOT/$f" ] || { echo "stage_pkg: missing $ROOT/$f" >&2; exit 2; }; done
if [ -s "$DST/STAGED" ] && [ "$(head -1 "$DST/STAGED")" = "$ROOT $MODE" ]; then echo "stage_pkg: $DST already staged from $ROOT"; exit 0; fi
mkdir -p "$DST"; rm -f "$DST/STAGED"

pcopy() {   # pcopy <src> <dst>: parallel dd streams over 4-GiB pieces
  local src=$1 dst=$2 size n t0 dt
  size=$(stat -L -c%s "$src"); n=$(( (size + 4294967295) / 4294967296 ))
  t0=$(date +%s.%N)
  rm -f "$dst"; truncate -s "$size" "$dst"
  # piece i = blocks [256 i, 256 i + 256) of 16 MiB; the last piece is short (dd stops at the end of the source)
  seq 0 $(( n - 1 )) | xargs -P "$STREAMS" -I{} sh -c \
    'dd if="$1" of="$2" bs=16M skip=$(( $3 * 256 )) seek=$(( $3 * 256 )) count=256 conv=notrunc status=none' _ "$src" "$dst" {}
  [ "$(stat -c%s "$dst")" = "$size" ] || { echo "stage_pkg: size of $dst differs" >&2; return 1; }
  dt=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN{d=b-a; if(d<0.001)d=0.001; print d}')
  awk -v f="$(basename "$src")" -v s="$size" -v d="$dt" -v n="$STREAMS" \
    'BEGIN{printf "stage_pkg: copied %s: %d B in %.1f s (%.0f MB/s, %d streams)\n", f, s, d, s/1e6/d, n}'
}

T0=$(date +%s)
if [ "$MODE" = link ]; then
  for f in $SMALL; do ln -sfn "$ROOT/pkg/$f" "$DST/$f"; done
  for f in $OPTIONAL; do [ -e "$ROOT/pkg/$f" ] && ln -sfn "$ROOT/pkg/$f" "$DST/$f"; done
  for f in $BIG; do ln -sfn "$ROOT/$f" "$DST/$(basename "$f")"; done
else
  for f in $SMALL; do cp "$ROOT/pkg/$f" "$DST/$f"; done
  for f in $OPTIONAL; do [ -e "$ROOT/pkg/$f" ] && cp "$ROOT/pkg/$f" "$DST/$f"; done
  for f in $BIG; do pcopy "$ROOT/$f" "$DST/$(basename "$f")"; done
fi
NTOK=$(stat -L -c%s "$DST/ppmd-bytes.uint8"); NPRI=$(stat -L -c%s "$DST/ppmd-probs.float16")
[ "$NPRI" = $(( NTOK * 416 )) ] || { echo "stage_pkg: priors $NPRI B != 416 x $NTOK tokens" >&2; exit 3; }
{ echo "$ROOT $MODE"; echo "n_tokens $NTOK"; echo "staged_s $(( $(date +%s) - T0 ))"; date -u +%FT%TZ; } > "$DST/STAGED"
echo "stage_pkg: $DST ready ($MODE), $NTOK tokens, $(( $(date +%s) - T0 )) s"
