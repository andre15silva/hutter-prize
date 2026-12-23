#!/bin/bash
#SBATCH -A berzelius-2026-371
#SBATCH -J hp108-dec
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH -t 00:30:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/108-floor/logs/%x-%j.out
# Slot 108 (copy of slot 107 dec107.sbatch): prefix decode of a stream kept by rt.sbatch MODE=enc, as ltrun.sbatch MODE=dec (slot 04/97): builds
# ./archive9 = [4 KiB filler][weights.c5][stream.bin][ArchivKopf{payload size, container size}], runs the same image
# as the decompressor (L1_DECODE=1) up to stream byte DSTOP and compares the decoded bytes with the encoder's coder
# input 0..DSTOP.
#   sbatch --export=ALL,BUILD=108-l1-f2,RES=$HP_RUNS/108-floor/rt,DSTOP=2505350 harness/slot108/dec108.sbatch
set -uo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
: "${BUILD:?}" "${RES:?}" "${DSTOP:?}"
BD="$HP_WORK/builds/$BUILD"
WD="/scratch/local/hp108-dec-$SLURM_JOB_ID"; mkdir -p "$WD/tmp"; cd "$WD"
W=weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5
cp "$BD/comp9.unpacked" ./cmix; chmod +x ./cmix
INFO="$RES/dec.env"
{ echo "job=$SLURM_JOB_ID"; echo "node=$(hostname)"; echo "build=$BUILD"
  echo "exe_sha256=$(sha256sum ./cmix | cut -d' ' -f1)"; echo "dstop=$DSTOP"; echo "start=$(date -u +%FT%TZ)"; } > "$INFO"
python3 -I -c '
import struct, sys
w = open(sys.argv[1], "rb").read(); s = open(sys.argv[2], "rb").read()
open("archive9", "wb").write(bytes(4096) + w + s + struct.pack("<ii", len(s), len(w)))' "$RES/weights.c5" "$RES/stream.bin"
T0=$(date +%s)
/usr/bin/time -v -o "$RES/dec_time.txt" apptainer exec --cleanenv --no-home --env PYTHONNOUSERSITE=1 -B /proj -B "$WD" \
  -B "$WD/tmp:/tmp" --pwd "$WD" "$HP_SIF" env L1_DECODE=1 L1_DSTOP="$DSTOP" L1_DLOG="$RES/l1_decode.tsv" ./cmix \
  > "$RES/dec_stdout.log" 2> "$RES/dec_stderr.log"
RC=$?
T1=$(date +%s)
D=.input_decomp.cmix.temp; [ -f "$D" ] || D=.cmix.temp
head -c $((DSTOP + 1)) "$RES/ref_prefix.bin" > ref.bin
{ echo "exit_code=$RC"; echo "wall_s=$((T1 - T0))"
  echo "decoded_bytes=$(stat -c %s "$D" 2>/dev/null)"; echo "decoded_sha256=$(sha256sum "$D" 2>/dev/null | cut -d' ' -f1)"
  echo "ref_bytes=$(stat -c %s ref.bin)"; echo "ref_sha256=$(sha256sum ref.bin | cut -d' ' -f1)"
  if cmp -s "$D" ref.bin; then echo "roundtrip=EXACT"
  else echo "roundtrip=DIFFERENT $(cmp "$D" ref.bin 2>&1 | head -1)"; fi
  echo "end=$(date -u +%FT%TZ)"; } >> "$INFO"
cat "$INFO"
cd /; rm -rf "$WD"
