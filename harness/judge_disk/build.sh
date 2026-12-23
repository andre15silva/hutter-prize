#!/bin/bash
# Build the slot 101 replay from the candidate's own PPMd sources (this branch = c94d7a2).
# Usage: build.sh OUTDIR   (runs g++ inside the project container)
set -euo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(cd "$HERE/../../compressor/src" && pwd)
OUT=${1:?outdir}; mkdir -p "$OUT/models"
for f in ppmd.cpp ppmd_page.cpp ppmd_page.h ppmd_page_ptr.h ppmd.h; do cp "$SRC/models/$f" "$OUT/models/$f"; done
cp "$HERE/replay_hooks.h" "$HERE/replay.cpp" "$OUT/"
awk '/unsigned char\* CodeWord\(unsigned r, unsigned char\* o\) \{/{on=1} on{print} on&&/^}/{exit}' "$SRC/preprocess/dictionary.cpp" > "$OUT/codeword.inc"
[ "$(wc -l < "$OUT/codeword.inc")" -gt 5 ] || { echo "CodeWord copy failed"; exit 1; }
P="$OUT/models/ppmd_page.cpp"
# hooks: every pread of a page goes through rp::pread_page, every pwrite through rp::pwrite_page
sed -i 's|#include "ppmd_page.h"|#include "ppmd_page.h"\n#include "../replay_hooks.h"|' "$P"
sed -i 's|return pread(V.fd, rahmen, SEITE, (off_t)(page_index << 12));|return rp::pread_page(V.fd, rahmen, page_index);|' "$P"
sed -i 's|pwrite(V.fd, |rp::pwrite_page(V.fd, |g' "$P"
# dyn_setze is called by the replay's schedule: make it visible
sed -i 's|^static int dyn_setze(unsigned long long N_neu) {|int dyn_setze(unsigned long long N_neu) {|; s|^static int dyn_setze(unsigned long long N_neu);||' "$P"
grep -c 'rp::pread_page' "$P" | grep -qx 1 || { echo "pread patch failed"; exit 1; }
[ "$(grep -c 'rp::pwrite_page' "$P")" -ge 3 ] || { echo "pwrite patch failed"; exit 1; }
grep -q '^int dyn_setze' "$P" || { echo "dyn_setze patch failed"; exit 1; }
cd "$OUT"
apptainer exec --cleanenv --no-home -B /proj "$HP_SIF" g++ -std=gnu++20 -O2 -march=x86-64-v3 -fno-strict-aliasing \
  -I "$OUT" -I "$SRC/models" -I "$SRC" replay.cpp -o replay 2> build.log || { tail -40 build.log; exit 1; }
diff <(sed 's|rp::pread_page(V.fd, rahmen, page_index)|pread(V.fd, rahmen, SEITE, (off_t)(page_index << 12))|; s|rp::pwrite_page(|pwrite(|g; /replay_hooks.h/d; s|^int dyn_setze|static int dyn_setze|' "$P") "$SRC/models/ppmd_page.cpp" && echo "pager copy = candidate's except for the hooks"
echo built "$OUT/replay"
