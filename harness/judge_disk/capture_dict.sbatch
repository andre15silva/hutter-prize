#!/bin/bash
#SBATCH -J hp101-dict
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=15900M
#SBATCH -t 00:40:00
#SBATCH -o logs/%x-%j.out
# Slot 101: (1) keep the candidate's .dict (it waits as .dict.ta while the model is built);
# (2) smoke-test the replay over the first RP_STOP bytes in this 15.9 GB cgroup.
set -uo pipefail
source "${HP_REPO:-/proj/assert-berzelius/users/x_andaf/hutter-prize}/harness/env.sh"
EXE=$HP_WORK/builds/80-rel-b80wfin-b5h/comp9
OUT=$HP_RUNS/101-judge-disk/stream
WD="/scratch/local/hp101-$SLURM_JOB_ID"; mkdir -p "$WD/tmp"; cd "$WD"
cp "$EXE" ./comp9; chmod +x ./comp9; cp "$HP_ENWIK9" ./enwik9
apptainer exec --cleanenv --no-home -B /proj -B "$WD" -B "$WD/tmp:/tmp" --pwd "$WD" "$HP_SIF" ./comp9 > /dev/null 2> "$WD/err.log" &
PID=$!
while kill -0 $PID 2>/dev/null; do sleep 3; [ -s .dict.ta ] && break; done
sleep 3; cp .dict.ta "$OUT/dict"; kill $PID; sleep 2; pkill -u $USER -f "./comp9"
sha256sum "$OUT/dict"
cd /; rm -rf "$WD"
# smoke test
RD="/scratch/local/hp101r-$SLURM_JOB_ID"; mkdir -p "$RD/tmp"; cd "$RD"; cp "$OUT/dict" .dict
# apptainer --cleanenv passes only APPTAINERENV_* variables
export APPTAINERENV_RP_STREAM=$OUT/archive9.cmix.temp APPTAINERENV_RP_STOP=${RP_STOP:-40000000} \
  APPTAINERENV_RP_SCHED=cand APPTAINERENV_RP_RSS_KIB=10240000 APPTAINERENV_RP_META_POS=3743139 \
  APPTAINERENV_RP_ZEILE_POS=13023914 APPTAINERENV_RP_WARM_POS=13514276 APPTAINERENV_RP_REPORT_MB=4
/usr/bin/time -v apptainer exec --cleanenv --no-home -B /proj -B "$RD" -B "$RD/tmp:/tmp" --pwd "$RD" "$HP_SIF" \
  $HP_RUNS/101-judge-disk/bin/replay
cd /; rm -rf "$RD"
