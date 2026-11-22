#!/bin/bash
# Slot 26: CPU rehearsal of the KD-QAT arm.  sbatch -A $HP_ACCOUNT --export=ALL,ENVF=<env file> kdcheck.sbatch
#SBATCH -J s26-kdcheck
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:40:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/26-distill/logs/%x-%j.out
set -uo pipefail
WT=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/26
source $WT/harness/gpu/train_env.sh
export HPG=$WT/harness/gpu
set -a; source "${ENVF:?}"; set +a
T=/scratch/local/s26chk-$SLURM_JOB_ID; mkdir -p $T; trap 'rm -rf $T' EXIT
hp_train_env $T/pkg
export OMP_NUM_THREADS=4
cd $HP_T3/tree
echo "== 1. arm cfg = p2l2x20 cfg + name/out/kd only"
"$HP_PY" - $HP_WORK/runs/04-qgap/full/arms/p2l2x20/cfg.json $T/cfg.json "$KD_TEACHER" "$KD_ALPHA" "${KD_TAU:-1.0}" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c["kd"] = {"teacher": sys.argv[3], "alpha": float(sys.argv[4]), "tau": float(sys.argv[5]), "teacher_phase": "bf16"}
json.dump(c, open(sys.argv[2], "w"), indent=1)
print("kd =", c["kd"])
PY
echo "== 2. plumbing check (real model, CPU attention stand-in), student = arm start state of p2l2x20"
"$HP_PY" $WT/harness/slot26/gpu/kdcheck.py $T/cfg.json $HP_WORK/runs/04-qgap/full/arms/p2l2x20/init/start.tch 2>&1 | grep -v Warning
echo "== 3. scripts parse"; bash -n $HPG/qgap/qarm.sh && "$HP_PY" -c "import ast;ast.parse(open('$HPG/qgap/rx7r_kd.py').read())" && echo "parse OK"
echo "KDCHECK DONE"
