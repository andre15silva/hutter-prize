#!/bin/bash
# score_arm.sh <arm name> : NP2 export of a slot-47 GPU arm's final state -> L1 build (slot-47 build, L1_DUMP) ->
# L1 10 % run with the baseline FW rule (lite dump on). Chained with Slurm dependencies; prints the job ids.
set -euo pipefail
source /proj/assert-berzelius/users/x_andaf/hutter-prize/harness/env.sh
N="${1:?arm}"; A="$HP_WORK/runs/47-fw-head/gpu/$N"
$HP_WORK/venvs/train-env/.venv/bin/python -c 'import json,sys; m=json.load(open(sys.argv[1])); print("state epoch", m["epoch"], "step", m["step"])' "$A/train/state/state.json"
L=$HP_WORK/runs/47-fw-head/logs
j1=$(sbatch --parsable -A $HP_ACCOUNT -o $L/export-$N-%j.out $HP_WORK/wt/04-qgap/harness/gpu/qgap/export/export_arm.sbatch "$A" "$A/train/state/model.tch")
j2=$(sbatch --parsable -A $HP_ACCOUNT -d afterok:$j1 -o $L/%x-%j.out --export=ALL,REV=$(git -C $HP_WORK/wt/47 rev-parse c16942d),NAME=47-$N,SRC=$HP_WORK/wt/47/compressor,CONTAINER=$A/export/container.np2.c5,DEFS="-DL1_HARNESS=1 -DL1_DUMP=1" $HP_WORK/wt/24-build/harness/slurm/ltbuild.sbatch)
printf 'base\tlite=@RES@/fwlite.bin\n' > $HP_WORK/runs/47-fw-head/arms/l1-$N.tsv
j3=$(sbatch --parsable -A $HP_ACCOUNT -d afterok:$j2 -c 2 -t 12:00:00 --export=ALL,TAG=47-fw-head/l1-$N,BUILD=47-$N,ARMFILE=$HP_WORK/runs/47-fw-head/arms/l1-$N.tsv,STOP_PCT=10 $HP_WORK/wt/47/harness/fwhead/l1run47.sbatch)
echo "$N: export $j1 build $j2 l1 $j3"
