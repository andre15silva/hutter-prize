#!/bin/bash
# Slot 25: CPU rehearsal of a loop arm (everything that runs without a GPU).
#   sbatch -A $HP_ACCOUNT --export=ALL,OPS="9:layer:8;9:layer:9",ENVF=<env file> check25.sbatch
#SBATCH -J s25-check
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH -t 00:40:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/25-loop/logs/%x-%j.out
set -uo pipefail
WT=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/25
source $WT/harness/gpu/train_env.sh
L25=$WT/harness/slot25/gpu
export HPG=$WT/harness/gpu
[ -n "${ENVF:-}" ] && { set -a; source "$ENVF"; set +a; }
: "${OPS:?}"
T=/scratch/local/s25chk-$SLURM_JOB_ID; mkdir -p $T; trap 'rm -rf $T' EXIT
hp_train_env $T/pkg
export OMP_NUM_THREADS=4
cd $HP_T3/tree
echo "== 1. cost"; "$HP_PY" $L25/loop25.py cost --ops "$OPS"
echo "== 2. init on warm_bf16"
"$HP_PY" $L25/loop25.py init $HP_TRAIN/state/neif2-shipped/warm_bf16.tch $T/init.tch --ops "$OPS" | head -c 2000; echo
echo "== 3. plumbing check on the real model with the init state (strict load, bit-identity at g=0, grads, optimizer)"
"$HP_PY" $L25/loop25.py check --ops "$OPS" --init $T/init.tch --cfg $HP_WORK/runs/l0-train-a/recovery/cfg.json 2>&1 | grep -v Warning
echo "== 4. arm configuration = recovery cfg + name/out/init/stop_at/loop25 only"
RUN=$T; source $L25/lib.sh
E='c["name"]="l25_x"; c["out"]="/x/train"; c["init"]="'"$T/init.tch"'"; c["stop_at"]=16; c["loop25"]={"ops": "'"$OPS"'", "gscale": 10, "ckpt": True}; '
hp_cfg $HP_WORK/runs/l0-train-a/recovery/cfg.json $T/cfg.json "$E"
"$HP_PY" - $HP_WORK/runs/l0-train-a/recovery/cfg.json $T/cfg.json <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
print("keys that differ from the control:", diff)
assert set(diff) <= {"name", "out", "init", "stop_at", "loop25", "_hp_edit"}, diff
print("loop25 =", b["loop25"])
PY
echo "== 5. wrapper: patch + rx3a/rx3 model build through the patched arch.install (rx7q's path), strict init load"
"$HP_PY" - $T/cfg.json $L25 <<'PY'
import json, os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(1, sys.argv[2])
import torch, rx3, arch, loop25
c = json.load(open(sys.argv[1]))
loop25.patch(c["loop25"]["ops"], float(c["loop25"]["gscale"]), bool(c["loop25"]["ckpt"]))
raw, cfg = rx3.build_model(c, "bf16", torch.device("cpu"), True)
arch.install(raw, cfg, c["arch"], True)
rx3.load_init(raw, c["init"], True, torch.device("cpu"), True)
assert raw._loop25 and all(float(getattr(raw.blocks[o["after"]], "loop%d_g" % j)) == 0 for j, o in enumerate(raw._loop25["loop25"]["ops"]))
print("wrapper path OK: params", sum(p.numel() for p in raw.parameters()))
import ast; ast.parse(open(os.path.join(sys.argv[2], "rx7q_loop.py")).read()); print("rx7q_loop.py parses")
PY
echo "== 6. gate25 replay: the control against itself must pass every gate"
mkdir -p $T/selfarm/train; ln -s $HP_WORK/runs/l0-train-a/recovery/log.jsonl $T/selfarm/train/log.jsonl
cp $HP_WORK/runs/l0-train-a/recovery/result.json $T/selfarm/train/result.json
"$HP_PY" $L25/gate25.py check $T/selfarm --ref-log $HP_WORK/runs/l0-train-a/recovery/log.jsonl --ref-result $HP_WORK/runs/l0-train-a/recovery/result.json --dry; echo "rc=$?"
echo "== 6b. gate25 on slot 20's window-1024 arm (a real arm, worse than the control from the start)"
"$HP_PY" $L25/gate25.py check $HP_WORK/runs/05-growth/full/s20-win1024 --ref-log $HP_WORK/runs/l0-train-a/recovery/log.jsonl --ref-result $HP_WORK/runs/l0-train-a/recovery/result.json --dry; echo "rc=$?"
echo "== 7. scripts parse"; bash -n $L25/arm25.sh && bash -n $L25/bind25.sh && echo "shell OK"
[ -n "${ENVF:-}" ] && bash -n "$ENVF" && echo "env OK"
echo "CHECK25 DONE"
