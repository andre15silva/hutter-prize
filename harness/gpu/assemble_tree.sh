#!/bin/bash
# Assembles the transformer training tree exactly as upstream documents it
# (cmix-neif-2.0 training/README.md section 1) into $HP_TRAIN, from the read-only upstream clone:
#   cp tf/tree_upstream <tree>; cp tf/tree_overlay/. <tree>/; python3 tf/2_package/patch_paket11.py <tree>
# plus plain copies of tf/3_train and tf/2_package (the clone itself is never run from or modified).
# CPU only, seconds. Refuses to overwrite an existing tree.
#
# `cp -r`, not upstream's `cp -a`: preserving attributes of files on /proj fails with newer coreutils.
# Check: the content hash printed at the end must equal the "training tree ... content sha256" line of
# build_package.sh for the same upstream commit (cf27a60a04b311b8 for cmix-neif 2.0).
set -euo pipefail
source "$(dirname "$0")/train_env.sh"
U="${1:-$HP_WORK/upstream/cmix-neif-2.0}/training/tf"
[ -e "$HP_TRAIN/tree" ] && { echo "$HP_TRAIN/tree exists; remove it to assemble again" >&2; exit 1; }
mkdir -p "$HP_TRAIN"
rm -rf "$HP_TRAIN/tree.new"
cp -r "$U/tree_upstream" "$HP_TRAIN/tree.new"
cp -r "$U/tree_overlay/." "$HP_TRAIN/tree.new/"
for d in 3_train 2_package; do rm -rf "$HP_TRAIN/$d"; cp -r "$U/$d" "$HP_TRAIN/$d"; done
"$HP_PY" -I "$HP_TRAIN/2_package/patch_paket11.py" "$HP_TRAIN/tree.new" > "$HP_TRAIN/patch_paket11.log" 2>&1
mv "$HP_TRAIN/tree.new" "$HP_TRAIN/tree"
( cd "$HP_TRAIN/tree" && find . -type f ! -path '*/__pycache__/*' ! -name '*.pyc' -print0 | LC_ALL=C sort -z \
    | xargs -0 sha256sum | sha256sum | cut -c1-64 ) | tee "$HP_TRAIN/TREE_SHA256"
( cd "$HP_WORK/upstream/cmix-neif-2.0" && git rev-parse HEAD 2>/dev/null ) > "$HP_TRAIN/UPSTREAM_COMMIT" || true
