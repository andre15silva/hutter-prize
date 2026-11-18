#!/bin/bash
# l1_build.sh SRC_DIR OUT_DIR [DEFINES]
#
# Builds one variant of the compressor with the unmodified upstream recipe
# (compressor/build_and_construct_comp.sh: shipped PGO profile, LTO, two
# links for the function order, strip, pack, embedded blocks) and keeps the
# side products the L1 tools need.  Run it INSIDE the container.
#
#   SRC_DIR   a compressor source directory (e.g. <worktree>/compressor)
#   OUT_DIR   result directory, e.g. $HP_WORK/builds/02-<name>
#   DEFINES   extra compiler switches for every translation unit, e.g.
#             "-DL1_HARNESS=1".  Empty = the default build, which must come
#             out byte-identical to the published comp9 for the baseline source.
#
# Environment: DEBUG_ELF=1 additionally links the same objects' source again
# with -gline-tables-only and without -s (cmix.debug) and reports whether its
# code is identical to the shipped image (for perf symbolisation).
#
# Results in OUT_DIR:
#   comp9              the packed compressor, as build.sh would write it
#   comp9.unpacked     the same program without the packer: the linked image
#                      + the embedded blocks.  Starts in < 1 s instead of
#                      3 x 50 s and can be profiled with perf.  It cannot write
#                      a valid archive9 (no packed decompressor prefix); use
#                      it only for runs that stop early or whose archive is
#                      not needed.
#   cmix.unpacked, cmix.unpacked.map, symbol_order.txt   image and linker map
#   cmix.debug         (DEBUG_ELF=1) unstripped image with line tables
#   build.env          what was built, sha256 of the results
set -eu
SRC="$(cd "${1:?source dir}" && pwd)"; OUT="${2:?out dir}"; DEFS="${3:-}"
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd -P)"
WORK="$OUT/.build"
rm -rf "$WORK"; mkdir -p "$WORK" "$WORK/tmp"
(cd "$SRC" && tar cf - --exclude=./.build --exclude=./comp9 .) | (cd "$WORK" && tar xf -)
chmod -R u+w "$WORK"; rm -f "$WORK/install.sh" "$WORK/build.sh"
SRC_GIT="$(cd "$SRC" && git rev-parse HEAD 2>/dev/null || echo none)"
SRC_DIRTY="$(cd "$SRC" && git status --porcelain . 2>/dev/null | wc -l)"
cd "$WORK"
if [ -n "$DEFS" ]; then
  # The upstream script fixes the compiler in one line; the switches ride on
  # it, as the upstream dump tools do (make CC="clang++-18 -DTRAIN_MODE=n").
  grep -q '^CXX_BIN="clang++-\$LLVM_VER"$' build_and_construct_comp.sh \
    || { echo "l1_build: CXX_BIN line not found" >&2; exit 1; }
  sed -i "s|^CXX_BIN=\"clang++-\\\$LLVM_VER\"\$|CXX_BIN=\"clang++-\$LLVM_VER $DEFS\"|" build_and_construct_comp.sh
  grep -n '^CXX_BIN=' build_and_construct_comp.sh
fi
ENVI=(env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
      HOME="$WORK" TMPDIR="$WORK/tmp" LC_ALL=C LANG=C TZ=UTC)
"${ENVI[@]}" /bin/bash ./build_and_construct_comp.sh
[ -s run/cmix ] || { echo "l1_build: no binary" >&2; exit 1; }
cp -f run/cmix "$OUT/comp9"; chmod 0755 "$OUT/comp9"
cp -f cmix.unpacked cmix.unpacked.map symbol_order.txt "$OUT/"
# The unpacked program: image + the same appended blocks as comp9.
W=weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
cat cmix.unpacked run/comp_hints run/comp_order "run/$W" run/header.dat > "$OUT/comp9.unpacked"
chmod 0755 "$OUT/comp9.unpacked"
{
  echo "src=$SRC"; echo "defines=$DEFS"
  echo "src_git=$SRC_GIT"; echo "src_dirty=$SRC_DIRTY"   # state when the tree was copied
  echo "comp9_bytes=$(stat -c %s "$OUT/comp9")"
  echo "comp9_sha256=$(sha256sum "$OUT/comp9" | cut -d' ' -f1)"
  echo "unpacked_image_sha256=$(sha256sum "$OUT/cmix.unpacked" | cut -d' ' -f1)"
} > "$OUT/build.env"
if [ "${DEBUG_ELF:-0}" = 1 ]; then
  # Same sources, same profile, same function order; line tables added and
  # the symbol table kept.  -g must not change the generated code; that is
  # checked on the code sections, not assumed.
  CXX="clang++-18${DEFS:+ $DEFS} -gline-tables-only"
  "${ENVI[@]}" make CC="$CXX" CFLAGS_DEFINES="-DSEED=923 -DUPDATE_LIMIT=3000" STRIP_FLAG= prof_use -j \
    LINK_ORDER="-Wl,--symbol-ordering-file=$WORK/symbol_order.txt -Wl,--no-warn-symbol-ordering"
  cp -f cmix "$OUT/cmix.debug"
  same=yes
  for sec in .text .encoder_only .rodata .data; do
    llvm-objcopy-18 -O binary --only-section=$sec "$OUT/cmix.debug" tmp/dbg.bin 2>/dev/null || true
    llvm-objcopy-18 -O binary --only-section=$sec "$OUT/cmix.unpacked" tmp/rel.bin 2>/dev/null || true
    a=$(sha256sum < tmp/dbg.bin | cut -d' ' -f1); b=$(sha256sum < tmp/rel.bin | cut -d' ' -f1)
    echo "debug_section_${sec#.}=$([ "$a" = "$b" ] && echo identical || echo "DIFFERENT in $(cmp -l tmp/dbg.bin tmp/rel.bin | wc -l) bytes") of $(stat -c %s tmp/rel.bin)" >> "$OUT/build.env"
    [ "$a" = "$b" ] || same=no
  done
  echo "debug_code_identical=$same" >> "$OUT/build.env"
fi
cd "$OUT"; rm -rf "$WORK"
cat "$OUT/build.env"
