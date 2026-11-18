#!/bin/bash
# cpu_dryrun.sh <package root> <work dir>: CPU-side rehearsal of bringup.sh on a package (no GPU):
# staging (link), package statistics, upstream's interface check, configurations, model build + state load +
# loader for the strict and the bf16 evaluation. Needs ~8 GB RAM and a few minutes.
set -uo pipefail
source "$(dirname "$0")/train_env.sh"
ROOT="${1:?}"; W="${2:?}"; STATE="${HP_STATE:-$HP_TRAIN/state/neif2-shipped}"
mkdir -p "$W/cfg"; set -x
bash "$HP_GPU_DIR/stage_pkg.sh" "$ROOT" "$W/pkg" link || exit 1
STAGE_STREAMS=4 bash "$HP_GPU_DIR/stage_pkg.sh" "$ROOT" "${TMPDIR:-/scratch/local}/hp-dry-$$/pkg" copy; RC_COPY=$?
[ $RC_COPY = 0 ] && cmp "$ROOT/priors/ppmd-probs.float16" "${TMPDIR:-/scratch/local}/hp-dry-$$/pkg/ppmd-probs.float16" && echo "COPY IDENTICAL"
rm -rf "${TMPDIR:-/scratch/local}/hp-dry-$$"
hp_train_env "$W/pkg"
"$HP_PY" "$HP_GPU_DIR/pkg_stats.py" "$W/pkg" | head -c 3000
( cd "$TFT_TREE" && "$HP_PY" -m tft.dataset check "$W/pkg" ) | tail -5
EV='c["overrides"]["window_size"]=2048; c["eval"]=True; c["epochs"]=0; c["init_strict"]=True; '
"$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$HP_T3/chain/00_start_arch.json" "$W/cfg/eval-strict.json" "$EV"'c["name"]="eval_strict"; c["phase"]="fp32"; c["init"]="'"$STATE"'/strict.tch"; c["out"]="'"$W"'/eval-strict"'
"$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$HP_T3/chain/00_start_arch.json" "$W/cfg/eval-bf16.json" "$EV"'c["name"]="eval_bf16"; c["phase"]="bf16"; c["init"]="'"$STATE"'/warm_bf16.tch"; c["out"]="'"$W"'/eval-bf16"'
TM='c["epochs"]=400; c["state_every"]=0; c["keep_every"]=0; c["eval_every"]=0; c["eval_epochs"]=[]; '
"$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$HP_T3/chain/01_b1_bf16.json" "$W/cfg/time-bf16.json" "$TM"'c["name"]="time_bf16"; c["init"]="'"$STATE"'/warm_bf16.tch"; c["out"]="'"$W"'/time-bf16"; c["stop_step"]=160'
"$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$HP_T3/chain/06_qat.json" "$W/cfg/time-qat.json" "$TM"'c["name"]="time_qat"; c["init"]="'"$W"'/qat_start.tch"; c["mixed"]="'"$STATE"'/qrow.npz"; c["out"]="'"$W"'/time-qat"; c["stop_step"]=40; c["scale_steps"]=8; c["keep_epochs"]=[]; [c.pop(k, None) for k in ("init_opt", "init_opt_arch", "init_opt_phase")]'
"$HP_PY" "$HP_GPU_DIR/mkcfg.py" "$HP_T3/chain/07_fp32.json" "$W/cfg/time-fp32.json" 'c["name"]="time_fp32"; c["init"]="'"$STATE"'/strict.tch"; c["mixed"]="'"$STATE"'/qrow.npz"; c["out"]="'"$W"'/time-fp32"; c["epochs"]=3; c["eval"]=False'
grep -l '<W>' "$W"/cfg/*.json && echo "UNRESOLVED <W> IN A CONFIGURATION"
"$HP_PY" "$HP_T3/mlp_lift.py" "$STATE/warm_bf16.tch" "$W/qat_start.tch"
cd "$HP_T3/tree"
"$HP_PY" "$HP_GPU_DIR/cpu_dryrun.py" "$W/cfg/eval-strict.json"
DRYRUN_MB=2 "$HP_PY" "$HP_GPU_DIR/cpu_dryrun.py" "$W/cfg/eval-bf16.json"
# the bf16 warm state must also load strictly into the model rx7q builds (rx3.build_model + arch.install)
"$HP_PY" - "$W/cfg/time-bf16.json" "$W/cfg/time-qat.json" "$STATE/qrow.npz" <<'PY'
import json, os, sys
sys.path.insert(0, os.getcwd())
import torch, numpy as np
import rx3, arch
for p in sys.argv[1:3]:
    c = json.load(open(p)); ph = c.get("phase", "bf16")
    raw, cfg = rx3.build_model(c, ph, torch.device("cpu"), True)
    arch.install(raw, cfg, c.get("arch"), True)
    rx3.load_init(raw, c["init"], bool(c.get("init_strict", False)), torch.device("cpu"), True)
    if ph == "qat":
        n = rx3.install_mixed(raw, c["mixed"], True)
        q = [m for m in raw.modules() if isinstance(m, rx3.Quantize) and not m.batched]
        print("qat: %d weight quantizers, %d with per-row ranges from qrow.npz" % (len(q), n))
        assert n == len(np.load(sys.argv[3]).files), "qrow.npz names do not match the model"
    print("rx7 model %s: %d parameters, gradient_checkpointing %s" % (ph, sum(p.numel() for p in raw.parameters()), cfg.gradient_checkpointing))
os._exit(0)
PY
