#!/bin/bash
#SBATCH -J hp-ltrun
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 02:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/97-crumbs/logs/%x-%j.out
# Loader test (slot 04): exact round trip of a prefix of the coder stream with
# one build (made by ltbuild.sbatch, i.e. with -DL1_HARNESS=1 and the
# container's fingerprint).  Two modes, run as two jobs (afterok):
#
#   MODE=enc  the unpacked compressor image runs the real -e path on enwik9
#             (self-extraction of its embedded container, dictionary,
#             preprocessing) and stops after the stream byte at offset STOP
#             (L1_STOP).  Saved: the coded stream (stream.bin = 5-byte header +
#             coded bytes), the extracted container (weights.c5), the coder
#             input bytes 0..STOP (ref_prefix.bin), the checkpoint log.
#   MODE=dec  builds ./archive9 = [4 KiB filler][weights.c5][stream.bin]
#             [ArchivKopf{payload size, container size}], starts the same image
#             without arguments as the decompressor (L1_DECODE=1), which cuts the
#             container out of archive9, loads it and decodes the stream bytes
#             0..STOP (L1_DSTOP); the decoded bytes are compared with
#             ref_prefix.bin.
#
#   sbatch -A $HP_ACCOUNT --export=ALL,MODE=enc,BUILD=04-lt-x,OUTDIR=<dir>,STOP=15032100 ltrun.sbatch
#   sbatch -A $HP_ACCOUNT -d afterok:<encjob> --export=ALL,MODE=dec,BUILD=04-lt-x,OUTDIR=<dir>,STOP=15032100 ltrun.sbatch
#
# Every run needs ~10.3 GB: two cores.
# Slot 97: EXTRA_ENV="VAR=value ..." is passed to the program (e.g. HP97_COV_OUT for coverage builds).
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
: "${MODE:?}" "${BUILD:?}" "${OUTDIR:?}" "${STOP:?}"
BD="$HP_WORK/builds/$BUILD"; RES="$OUTDIR"; mkdir -p "$RES"
WD="/scratch/local/hp-lt-$SLURM_JOB_ID"; mkdir -p "$WD/tmp"; cd "$WD"
W=weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
cp "$BD/comp9.unpacked" ./cmix; chmod +x ./cmix
INFO="$RES/$MODE.env"
{
  echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "mode=$MODE"; echo "build=$BUILD"
  echo "exe_sha256=$(sha256sum ./cmix | cut -d' ' -f1)"
  echo "build_defines=$(sed -n 's/^defines=//p' "$BD/build.env")"
  echo "cpu_model=$(lscpu | sed -n 's/^Model name: *//p')"; echo "stop=$STOP"
  echo "start=$(date -u +%FT%TZ)"
} > "$INFO"
APP=(apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B "$WD" -B "$WD/tmp:/tmp" --pwd "$WD" "$HP_SIF")
T0=$(date +%s)
if [ "$MODE" = enc ]; then
  cp "$HP_ENWIK9" ./enwik9
  /usr/bin/time -v -o "$RES/enc_time.txt" "${APP[@]}" env PATH="$WD:/usr/local/bin:/usr/bin:/bin" \
    L1_LOG="$RES/l1_progress.tsv" L1_STOP="$STOP" ${EXTRA_ENV:-} ./cmix > "$RES/enc_stdout.log" 2> "$RES/enc_stderr.log"
  RC=$?
  T1=$(date +%s)
  ls -la "$WD" > "$RES/enc_ls.txt"
  cp -f archive9 "$RES/stream.bin"
  cp -f "$W" "$RES/weights.c5"
  head -c $((STOP + 1)) archive9.cmix.temp > "$RES/ref_prefix.bin"
  {
    echo "exit_code=$RC"; echo "wall_s=$((T1 - T0))"
    echo "last_lines=$(grep -v '^#' "$RES/l1_progress.tsv" | tail -2 | tr '\t\n' ' |')"
    echo "stream_bytes=$(stat -c %s "$RES/stream.bin")"
    echo "coded_bytes=$(( $(stat -c %s "$RES/stream.bin") - 5 ))"
    echo "weights_extracted_sha256=$(sha256sum "$RES/weights.c5" | cut -d' ' -f1)"
    echo "weights_extracted_bytes=$(stat -c %s "$RES/weights.c5")"
    echo "ref_prefix_bytes=$(stat -c %s "$RES/ref_prefix.bin")"
    echo "ref_prefix_sha256=$(sha256sum "$RES/ref_prefix.bin" | cut -d' ' -f1)"
    echo "full_stream_bytes=$(stat -c %s archive9.cmix.temp)"
  } >> "$INFO"
else
  python3 -I -c '
import struct, sys
w = open(sys.argv[1], "rb").read(); s = open(sys.argv[2], "rb").read()
open("archive9", "wb").write(bytes(4096) + w + s + struct.pack("<ii", len(s), len(w)))' \
    "$RES/weights.c5" "$RES/stream.bin"
  /usr/bin/time -v -o "$RES/dec_time.txt" "${APP[@]}" env L1_DECODE=1 L1_DSTOP="$STOP" \
    L1_DLOG="$RES/l1_decode.tsv" ${EXTRA_ENV:-} ./cmix > "$RES/dec_stdout.log" 2> "$RES/dec_stderr.log"
  RC=$?
  T1=$(date +%s)
  ls -la "$WD" > "$RES/dec_ls.txt"
  D=.input_decomp.cmix.temp; [ -f "$D" ] || D=.cmix.temp   # slot 42: the L1_DSTOP decoder writes .cmix.temp
  {
    echo "exit_code=$RC"; echo "wall_s=$((T1 - T0))"
    echo "decode_line=$(grep -v '^#' "$RES/l1_decode.tsv" 2>/dev/null | tr '\t' ' ')"
    echo "weights_cut_sha256=$(sha256sum "$W" 2>/dev/null | cut -d' ' -f1)"
    echo "decoded_bytes=$(stat -c %s "$D" 2>/dev/null)"
    echo "decoded_sha256=$(sha256sum "$D" 2>/dev/null | cut -d' ' -f1)"
    if cmp -s "$D" "$RES/ref_prefix.bin"; then echo "roundtrip=EXACT"
    else echo "roundtrip=DIFFERENT $(cmp "$D" "$RES/ref_prefix.bin" 2>&1 | head -1)"; fi
  } >> "$INFO"
  [ -f "$D" ] && cp -f "$D" "$RES/decoded_prefix.bin"
fi
echo "end=$(date -u +%FT%TZ)" >> "$INFO"
cat "$INFO"
cd /; rm -rf "$WD"
