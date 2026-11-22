#!/usr/bin/env python3
"""test_resize_cpu.py <workdir>: CPU unit test of mlp_resize.py (no GPU, ~1 min).

1. Builds the bf16 model (rx3.build_model + arch.install, d_mlp 1024) and real optimizers (pysrc make_optimizers,
   FastMuon as rx7q installs it), loads the shipped warm state, fills every Muon/AdamW moment with random values and
   saves a rx7q-format state dir (model.tch, opt.pt, state.json).
2. Random saliency -> prune to 768; graft the state dir to 1280 and to 768.
3. Checks: model invariants (mlp_resize.check), every Muon momentum of a non-MLP matrix and every AdamW moment
   unchanged, MLP momenta padded with zeros (widen) / sliced with the kept indices (prune), and that the resized
   opt.pt loads into optimizers built for the resized model (load_state_dict accepts the shapes; the momenta land on
   the parameters with the expected names).
Needs harness/gpu/train_env.sh + hp_train_env (for the model geometry env).
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3  # noqa: E402
import arch  # noqa: E402
from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig, make_optimizers  # noqa: E402

W = sys.argv[1]
os.makedirs(W, exist_ok=True)
WARM = os.path.join(os.environ["HP_TRAIN"], "state", "neif2-shipped", "warm_bf16.tch")
CFG = json.load(open(os.path.join(os.environ["HP_T3"], "chain", "01_b1_bf16.json")))
PY = sys.executable
R = os.path.join(HERE, "mlp_resize.py")


def build(d):
    c = json.loads(json.dumps(CFG))
    c["overrides"]["d_mlp"] = d
    raw, cfg = rx3.build_model(c, "bf16", torch.device("cpu"), False)
    arch.install(raw, cfg, c["arch"], False)
    import fastmuon
    fastmuon.install(verbose=False)
    make_optimizers.__globals__["Muon"] = fastmuon.FastMuon
    opts = make_optimizers(raw, OptimizerConfig(
        learning_rate_multiplier_schedule=lambda f: 1.0,
        second_order_config=MuonConfig(base_learning_rate=5e-4, weight_decay=0.1, momentum=0.95, adjust_lr_fn="match_rms_adamw"),
        adamw_config=AdamWConfig(base_learning_rate=5e-4, weight_decay=0.01, betas=(0.95, 0.99))))
    return raw, opts


def named_state(raw, opts):
    names = {id(p): n for n, p in raw.named_parameters()}
    out = {}
    for which, o in (("muon", opts.second_order), ("adamw", opts.adamw)):
        for g in o.param_groups:
            for p in g["params"]:
                if p in o.state:
                    out[names[id(p)]] = (which, {k: v.clone() for k, v in o.state[p].items() if torch.is_tensor(v)})
    return out


def run(*a):
    r = subprocess.run([PY, R] + list(a), capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-3000:] if r.returncode else "")
    assert r.returncode == 0, a
    return r


fails = []
raw, opts = build(1024)
raw.load_state_dict(torch.load(WARM, map_location="cpu", weights_only=True), strict=True)
g = torch.Generator().manual_seed(0)
for o in (opts.second_order, opts.adamw):
    for grp in o.param_groups:
        for p in grp["params"]:
            if o is opts.second_order:
                o.state[p]["momentum_buffer"] = torch.randn(p.shape, generator=g)
            else:
                o.state[p] = {"step": torch.tensor(7.0), "exp_avg": torch.randn(p.shape, generator=g),
                              "exp_avg_sq": torch.rand(p.shape, generator=g)}
src = os.path.join(W, "state1024")
os.makedirs(src, exist_ok=True)
torch.save(raw.state_dict(), os.path.join(src, "model.tch"))
torch.save({"second_order": opts.second_order.state_dict(), "adamw": opts.adamw.state_dict()}, os.path.join(src, "opt.pt"))
json.dump({"step": 1090, "epoch": 2, "plan": {"overrides": CFG["overrides"]}}, open(os.path.join(src, "state.json"), "w"))
ref = named_state(raw, opts)

rs = np.random.default_rng(1)
np.savez(os.path.join(W, "sal.npz"), **{"L%d" % l: rs.random(1024) for l in range(16)})
run("prune", WARM, os.path.join(W, "p768.tch"), "--d-new", "768", "--saliency", os.path.join(W, "sal.npz"))
run("check", WARM, os.path.join(W, "p768.tch"), "--meta", os.path.join(W, "p768.tch.json"))

for d in (1280, 768):
    dst = os.path.join(W, "graft%d" % d)
    run("graft", src, dst, "--d-new", str(d), "--saliency", os.path.join(W, "sal.npz"))
    meta = json.load(open(os.path.join(dst, "resize.json")))
    raw2, opts2 = build(d)
    raw2.load_state_dict(torch.load(os.path.join(dst, "model.tch"), map_location="cpu", weights_only=True), strict=True)
    o = torch.load(os.path.join(dst, "opt.pt"), map_location="cpu", weights_only=False)
    opts2.second_order.load_state_dict(o["second_order"])
    opts2.adamw.load_state_dict(o["adamw"])
    new = named_state(raw2, opts2)
    if set(new) != set(ref):
        fails.append("graft%d: state names differ" % d)
    for n, (which, st) in ref.items():
        st2 = new[n][1]
        for k, v in st.items():
            v2 = st2[k]
            if ".mlp.up.weight" in n or ".mlp.down.weight" in n:
                l = n.split(".")[1]
                ax = 0 if ".mlp.up." in n else 1
                if d > 1024:
                    ok = torch.equal(v2.narrow(ax, 0, 1024), v) and not bool(v2.narrow(ax, 1024, d - 1024).ne(0).any())
                else:
                    ok = torch.equal(v2, v.index_select(ax, torch.as_tensor(meta["kept"][l])))
            else:
                ok = torch.equal(v2, v)
            if not ok:
                fails.append("graft%d: %s %s %s mismatch" % (d, which, n, k))
    st = json.load(open(os.path.join(dst, "state.json")))
    if st["step"] != 1090 or "sha256_opt.pt" not in st:
        fails.append("graft%d: state.json" % d)
print(json.dumps({"ok": not fails, "fails": fails[:20], "n_fails": len(fails)}, indent=1))
sys.exit(1 if fails else 0)
