#!/bin/bash
#SBATCH -A berzelius-2026-259
#SBATCH -p berzelius-cpu
#SBATCH -J hp-q04-export
#SBATCH -c 4
#SBATCH -t 02:00:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/04-qgap/export-test/%j.out
# validate.sbatch: tch_to_container.sh on the shipped weights as an fp32-phase state (strict.tch + qrow.npz),
# compared with the shipped container; plus the |q| > 7 tests (raw path via pack_raw.py, trainer path via the
# full export).  Scripts are snapshotted into the run directory first and executed from there.
set -euo pipefail
WT=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/04-qgap
export HP_GPU_DIR="$WT/harness/gpu"
source "$HP_GPU_DIR/train_env.sh"
RUN="$HP_RUNS/04-qgap/export-test/$SLURM_JOB_ID"
mkdir -p "$RUN/scripts"
cp -r "$WT/harness/gpu/qgap/export/." "$RUN/scripts/"
cp "$WT/harness/gpu/pack_raw.py" "$RUN/scripts/"
rm -rf "$RUN/scripts/__pycache__"
X="$RUN/scripts"
ST="$HP_TRAIN/state/neif2-shipped"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
T0=$(date +%s)

# shipped container decoded (reference for the diff)
( "$HP_PY" -I "$HP_T3/export/np2/np2_container.py" read "$HP_BASE_CONTAINER" "$RUN/shipped.raw" > "$RUN/shipped_read.log" 2>&1 ) &
PID_READ=$!
# trainer-side |q|>7 input
mkdir -p "$RUN/qwide_tch"
"$HP_PY" "$X/qwide_tch.py" "$ST/strict.tch" "$ST/qrow.npz" "$RUN/qwide_tch/in.tch" "$RUN/qwide_tch/in_qrow.npz" \
  | tee "$RUN/qwide_tch/prep.log"
( bash "$X/tch_to_container.sh" "$RUN/qwide_tch/in.tch" "$RUN/qwide_tch" "$RUN/qwide_tch/in_qrow.npz" \
    > "$RUN/qwide_tch/run.log" 2>&1; echo "exit $?" >> "$RUN/qwide_tch/run.log" ) &

# main: the shipped weights through the export chain
TS=$(date +%s)
bash "$X/tch_to_container.sh" "$ST/strict.tch" "$RUN/strict" "$ST/qrow.npz" 2>&1 | tee "$RUN/strict.log" || echo "MAIN EXPORT FAILED"
echo "main export wall $(( $(date +%s) - TS )) s" | tee -a "$RUN/strict.log"
wait $PID_READ || true
echo "SHIPPED $HP_BASE_CONTAINER_BYTES $HP_BASE_CONTAINER_SHA256"
cmp "$RUN/strict/container.np2.c5" "$HP_BASE_CONTAINER" && echo "BYTE-IDENTICAL to the shipped container" \
  || echo "container differs from the shipped one"
"$HP_PY" "$X/diff_raw.py" "$RUN/shipped.raw" "$RUN/strict/raw.bin" 2>&1 | tee "$RUN/diff_shipped_vs_strict.txt" || true

# raw-side |q|>7: one MLP-up row on a +-14 grid, packed with the shipped writer options
mkdir -p "$RUN/qwide_raw"
"$HP_PY" "$X/qwide.py" "$RUN/strict/raw.bin" "$RUN/qwide_raw/qwide.raw" 2>&1 | tee "$RUN/qwide_raw/log"
( "$HP_PY" "$X/pack_raw.py" "$RUN/qwide_raw/qwide.raw" "$RUN/qwide_raw/container.np2.c5" "$RUN/qwide_raw" \
    >> "$RUN/qwide_raw/log" 2>&1; echo "exit $?" >> "$RUN/qwide_raw/log" ) &
mkdir -p "$RUN/base_raw"
( "$HP_PY" "$X/pack_raw.py" "$RUN/strict/raw.bin" "$RUN/base_raw/container.np2.c5" "$RUN/base_raw" \
    > "$RUN/base_raw/log" 2>&1; echo "exit $?" >> "$RUN/base_raw/log" ) &
wait
tail -n 3 "$RUN/qwide_raw/log" "$RUN/base_raw/log" "$RUN/qwide_tch/run.log"
if [ -s "$RUN/qwide_raw/container.np2.c5" ]; then
  "$HP_PY" -I "$HP_T3/export/np2/np2_container.py" read "$RUN/qwide_raw/container.np2.c5" "$RUN/qwide_raw/back.raw"
  echo "--- qwide_raw: decoded vs packed input"; "$HP_PY" "$X/diff_raw.py" "$RUN/qwide_raw/qwide.raw" "$RUN/qwide_raw/back.raw" || true
fi
if [ -s "$RUN/qwide_tch/raw.bin" ]; then
  echo "--- qwide_tch: decoded vs strict"; "$HP_PY" "$X/diff_raw.py" "$RUN/strict/raw.bin" "$RUN/qwide_tch/raw.bin" || true
fi
echo "total wall $(( $(date +%s) - T0 )) s"
