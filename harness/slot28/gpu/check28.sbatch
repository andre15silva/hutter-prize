#!/bin/bash
# Slot 28: CPU rehearsal of the width-sweep arms (everything that runs without a GPU).
#   sbatch -A $HP_ACCOUNT harness/slot28/gpu/check28.sbatch
#SBATCH -J s28-check
#SBATCH -p berzelius-cpu
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=28G
#SBATCH -t 00:45:00
#SBATCH -o /proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/28-size/logs/%x-%j.out
set -uo pipefail
WT=/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/28
source $WT/harness/gpu/train_env.sh
export HPG=$WT/harness/gpu
L28=$WT/harness/slot28/gpu
CTL=$HP_WORK/runs/l0-train-a/recovery
WARM=$HP_TRAIN/state/neif2-shipped/warm_bf16.tch
SALC40=$HP_WORK/runs/05-growth/c40/p768/init/fisher.npz     # stand-in saliency (C40); the arms compute theirs on the full package
T=/scratch/local/s28chk-$SLURM_JOB_ID; mkdir -p $T; trap 'rm -rf $T' EXIT
hp_train_env $T/pkg
export OMP_NUM_THREADS=4
R="$HP_PY $HPG/growth/mlp_resize.py"
FAIL=0
ok() { if [ "$1" = 0 ]; then echo "PASS $2"; else echo "FAIL $2"; FAIL=1; fi; }

echo "== 1. resize the parent to every sweep width + invariants + strict CPU load into rx3.build_model(d_mlp)"
for spec in "prune 512" "prune 768" "widen 1536" "widen 1280"; do
  set -- $spec
  if [ $1 = prune ]; then $R prune $WARM $T/i$2.tch --d-new $2 --saliency $SALC40 --meta $T/i$2.json > $T/r$2.log 2>&1
  else $R widen $WARM $T/i$2.tch --d-new $2 --seed 5 --init random --scale 1 --meta $T/i$2.json > $T/r$2.log 2>&1; fi
  ok $? "resize $spec"
  $R check $WARM $T/i$2.tch --meta $T/i$2.json --build > $T/c$2.json 2>&1; ok $? "check --build $spec"
  tail -c 600 $T/c$2.json; echo
done
echo "== 2. nested prune sets (512 units are a subset of 768 units, same saliency) and params"
"$HP_PY" - $T <<'PY'
import json, sys, torch
T = sys.argv[1]
m5, m7 = (json.load(open("%s/i%d.json" % (T, d))) for d in (512, 768))
k5, k7 = m5.get("kept") or m5.get("keep"), m7.get("kept") or m7.get("keep")
if k5 and k7:
    sub = all(set(k5[l]) <= set(k7[l]) for l in k5)
    print("nested:", sub); assert sub
else:
    print("meta keys:", sorted(m5)[:12])
for d in (512, 768, 1280, 1536):
    sd = torch.load("%s/i%d.tch" % (T, d), map_location="cpu")
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    n = sum(v.numel() for k, v in sd.items() if torch.is_tensor(v) and v.is_floating_point())
    print("d_mlp %d: floating params in state %d (formula 2,994,140 + 6,144 d = %d)" % (d, n, 2994140 + 6144 * d))
PY
ok $? "nested sets / params"
echo "== 3. arm configuration = recovery cfg + name/out/init/stop_at/d_mlp only"
RUN=$T; source $HPG/growth/lib.sh
for d in 512 1536; do
  E='c["name"]="s28_x"; c["out"]="/x/train"; c["init"]="'"$T/i$d.tch"'"; c["overrides"]["d_mlp"]='"$d"'; c["stop_at"]=16; '
  hp_cfg $CTL/cfg.json $T/cfg$d.json "$E"
  "$HP_PY" - $CTL/cfg.json $T/cfg$d.json $d <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
diff = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
od = sorted(k for k in set(a["overrides"]) | set(b["overrides"]) if a["overrides"].get(k) != b["overrides"].get(k))
print("keys that differ:", diff, "overrides that differ:", od, "d_mlp", b["overrides"]["d_mlp"], "stop_at", b["stop_at"])
assert set(diff) <= {"name", "out", "init", "stop_at", "overrides", "_hp_edit"} and od == ["d_mlp"], (diff, od)
assert b["epochs"] == 60 and b["eval_epochs"] == [4, 16, 32, 48] and b["seed"] == a["seed"]
PY
  ok $? "cfg d_mlp $d"
done
echo "== 4. gate28 replays (--dry)"
G="$HP_PY $L28/gate28.py check"
REF="--ref-log $CTL/log.jsonl --ref-result $CTL/result.json"
mkdir -p $T/self/train $T/self/eval0
ln -s $CTL/log.jsonl $T/self/train/log.jsonl; cp $CTL/result.json $T/self/train/result.json
cp $HP_WORK/runs/l0-train-a/eval-bf16-start/result.json $T/self/eval0/result.json
GATE_KIND=widen GATE_KILL=-0.0242 GATE_AWARD=-0.0305 $G $T/self $REF --dry; rc=$?; ok $rc "4a control vs itself as a widen arm: every gate passes (verdict KILL expected: dCE 0)"
GATE_KIND=widen $G $HP_WORK/runs/05-growth/full/s20-win1024 $REF --dry; rc=$?; [ $rc = 2 ]; ok $? "4b slot 20 win1024 (worse arm): a gate must fail (rc=$rc)"
"$HP_PY" - $CTL $T/fake <<'PY'
# synthetic prune arm: eval0 +0.30 bits; train loss = control + 0.30*ln2*exp(-step/120) + 0.020 nats; evals +0.03 (e4), +0.028 (e16)
import json, math, os, sys
ctl, out = sys.argv[1:3]
os.makedirs(out + "/train", exist_ok=True); os.makedirs(out + "/eval0", exist_ok=True)
with open(ctl + "/log.jsonl") as f, open(out + "/train/log.jsonl", "w") as g:
    for line in f:
        r = json.loads(line)
        if "train/loss" in r and r["step"] <= 9000:
            r["train/loss"] += 0.30 * math.log(2) * math.exp(-r["step"] / 120.0) + 0.020
            g.write(json.dumps(r) + "\n")
res = json.load(open(ctl + "/result.json"))
ev = [dict(e, bits_per_tok=e["bits_per_tok"] + {4: 0.03, 16: 0.028}.get(e["epoch"], 0)) for e in res["evals"] if e["epoch"] in (4, 16)]
json.dump({"evals": ev}, open(out + "/train/result.json", "w"))
json.dump({"evals": [{"epoch": 0, "bits_per_tok": 1.4089133197174766 + 0.30}]}, open(out + "/eval0/result.json", "w"))
PY
GATE_KIND=prune GATE_G0=0.6 GATE_G2ABS=0.15 GATE_G4=0.0372 GATE_KILL=0.0248 GATE_AWARD=0.0076 $G $T/fake $REF --dry; rc=$?
ok $rc "4c synthetic recovering prune arm passes G0-G4 (verdict KILL: +0.028 > +0.0248)"
GATE_KIND=prune GATE_G0=0.2 $G $T/fake $REF --dry > /dev/null; rc=$?; [ $rc = 2 ]; ok $? "4d same arm with G0 0.2 must fail"
echo "== 5. watcher reads the control's top-level log.jsonl as reference"
mkdir -p $T/fake/watch; echo $CTL > $T/fake/watch/ref
"$HP_PY" $HPG/watch/watch.py check $T/fake --out-dir $T/fakewatch --quiet; rc=$?
"$HP_PY" -c "import json,sys; s=json.load(open(sys.argv[1])); print('watch: step', s.get('step'), 'loss-ref', s.get('loss_minus_ref'), 'ref', s.get('ref')); assert s.get('ref_loss') is not None" $T/fakewatch/status.json
ok $? "5 watcher status with reference loss (check rc=$rc)"
echo "== 6. scripts parse, launcher binds"
bash -n $L28/arm28.sh && bash -n $L28/bind28.sh && for f in $L28/envs/*.env; do bash -n $f || exit 1; done; ok $? "shell syntax"
sed -e "s|@SLOT@|s28-test|g" $L28/launcher28.sh.in > $T/launcher.sh && bash -n $T/launcher.sh; ok $? "launcher template"
echo "== 7. pricing script"
python3 $WT/harness/slot28/frontier.py --out $T/fr --mc 500 > $T/fr.txt 2>&1; ok $? "frontier.py"; grep -c . $T/fr.txt
[ $FAIL = 0 ] && echo "CHECK28 PASS" || echo "CHECK28 FAIL"
