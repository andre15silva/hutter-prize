#!/bin/bash
# cpu_test.sh <out dir>: CPU rehearsal of ftrec.sh up to the first GPU-only step: patched trainer copy, grid file, lift of
# every start state, the arm configurations, and a CPU model build + strict load + mixed install of each start state
# with the arm's QAT configuration (rx3.build_model + arch.install + load_init + install_mixed, as cpu_dryrun.sh).
set -euo pipefail
X12="$(cd "$(dirname "$0")" && pwd)"
source "$X12/../../../gpu/train_env.sh"
O="${1:?}"; mkdir -p "$O"
STATE="$HP_TRAIN/state/neif2-shipped"; SCR="$HP_RUNS/l0-screen03/18345876"
T3C="$O/3_train"; rm -rf "$T3C"; cp -r "$HP_T3" "$T3C"
"$HP_PY" "$X12/patch_rx7r.py" "$HP_T3/tree/rx7r.py" "$T3C/tree/rx7r_s12.py"
"$HP_PY" -m py_compile "$T3C/tree/rx7r_s12.py"
"$HP_PY" "$X12/from04/qarm_util.py" mixed "$STATE/qrow.npz" 7 "$O/mixed_q7.npz"
hp_train_env /nonexistent
for spec in ship:$STATE/strict.tch:0.05 c07:$SCR/c07-snap7-full/state/strict.tch:0.20 c05:$SCR/c05-snap7-m0100k/state/strict.tch:0.05; do
  IFS=: read -r ARM START MULT <<< "$spec"
  "$HP_PY" -I "$T3C/mlp_lift.py" "$START" "$O/$ARM-start.tch"
  E='c["name"]="s12_'"$ARM"'"; c["out"]="'"$O"'/'"$ARM"'"; c["init"]="'"$O/$ARM-start.tch"'"; c["mixed"]="'"$O"'/mixed_q7.npz"; '
  E="$E"'c["epochs"]=1; c["eval_epochs"]=[]; c["keep_every"]=0; c["keep_epochs"]=[]; c["state_every"]=0; '
  E="$E"'c["scale_steps"]=64; c["rate_term"]["lambda"]=2.7e-9; c["lr"]=0.0005; c["cosine_exact"]={"from": '"$MULT"', "to": '"$MULT"'}; '
  E="$E"'c["stop_step"]=114; c["save_steps"]=[38,114]; c.pop("init_only", None); '
  "$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$T3C/chain/06_qat.json" "$O/$ARM.json" "$E"
  ( cd "$T3C/tree" && "$HP_PY" - "$O/$ARM.json" <<'PY'
import json, sys, os
sys.path.insert(0, os.getcwd())
import torch, rx3, arch
c = json.load(open(sys.argv[1])); ph = c["phase"]
raw, cfg = rx3.build_model(c, ph, torch.device("cpu"), True)
arch.install(raw, cfg, c.get("arch"), True)
rx3.load_init(raw, c["init"], bool(c.get("init_strict", False)), torch.device("cpu"), True)
n = rx3.install_mixed(raw, c["mixed"], True)
print("CPU-TEST OK %s phase %s lr %s cosine %s stop %s save %s mixed-installed %s" % (c["name"], ph, c["lr"], c["cosine_exact"], c["stop_step"], c["save_steps"], n))
PY
  )
done
echo "CPU TEST DONE"
