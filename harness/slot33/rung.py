#!/usr/bin/env python3
"""Slot 33: scaling-ladder rungs. Geometry table and run configurations for rx7q.py.

A rung is (package, geometry). The geometry keeps the leader's block exactly (16 layers [KDA,KDA,KDA,attn] x 4,
1 KV head, value embeddings on layers 3/7/11/15, AttnRes replace/block 2, prior embedding + prior logit mixing,
the two predecessor tokens and the match channel) and shrinks only the width: d_model = d, 3 query heads and 3 KDA
heads of d/3, d_mlp = 16 d / 3 (the full model is d 192, heads 64, d_mlp 1024).

    rung.py mk <out.json> --geom g60 --name N --out DIR [--epochs E] [--lr X] [--init PATH] [--stop-at K]
               [--stop-step S] [--evals 4,16] [--seed 1] [--plan b1|recovery] [--set 'python statements on c']
    rung.py params --geom g60            parameter count (CPU build)

The template is upstream's 01_b1_bf16.json (lr 5e-4, rewarm 0.1 -> 1 over 2 %, cosine to 0.025, fastmuon, compile).
--plan recovery = the same keys as runs/l0-train-a/recovery/cfg.json (which is that template with a 60-epoch plan).
"""
import argparse
import json
import os
import sys

FULL = {"d": 192, "dh": 64, "mlp": 1024}
GEOMS = {
    "g24": (24, 8, 128),
    "g30": (30, 10, 160),
    "g36": (36, 12, 192),
    "g42": (42, 14, 224),
    "g48": (48, 16, 256),
    "g60": (60, 20, 320),
    "g72": (72, 24, 384),
    "g96": (96, 32, 512),
    "g192": (192, 64, 1024),
}


def geom_overrides(name, mlp_mult=1.0):
    d, dh, mlp = GEOMS[name]
    return {"d_model": d, "d_head": dh, "kimi_linear_d_head": dh, "d_mlp": int(round(mlp * mlp_mult))}


def template():
    t3 = os.environ.get("HP_T3") or os.path.join(os.environ["HP_WORK"], "train", "3_train")
    return json.load(open(os.path.join(t3, "chain", "01_b1_bf16.json")))


def cmd_mk(a):
    c = template()
    c["overrides"].update(geom_overrides(a.geom, a.mlp_mult))
    c["name"] = a.name
    c["out"] = a.out
    c["epochs"] = a.epochs
    c["lr"] = a.lr
    c["seed"] = a.seed
    c["init"] = a.init or None
    c["init_strict"] = True
    c["state_every"] = 1
    c["keep_every"] = a.keep_every
    c["eval_every"] = 0
    c["eval_epochs"] = [int(x) for x in a.evals.split(",") if x.strip()] if a.evals else []
    c["log_every"] = a.log_every
    if a.stop_at:
        c["stop_at"] = a.stop_at
    if a.stop_step:
        c["stop_step"] = a.stop_step
    if a.set:
        exec(a.set)
    c["_slot33"] = {"geom": a.geom, "mlp_mult": a.mlp_mult, "argv": sys.argv[1:]}
    json.dump(c, open(a.cfg, "w"), indent=1)


def cmd_params(a):
    os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
    sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
    os.chdir(os.path.join(os.environ["HP_T3"], "tree"))
    import torch
    import rx3
    import arch
    c = template()
    c["overrides"].update(geom_overrides(a.geom, a.mlp_mult))
    raw, cfg = rx3.build_model(c, "bf16", torch.device("cpu"), False)
    arch.install(raw, cfg, c.get("arch"), False)
    n = sum(p.numel() for p in raw.parameters())
    print(json.dumps({"geom": a.geom, "mlp_mult": a.mlp_mult, "params": n}))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("mk")
    m.add_argument("cfg")
    m.add_argument("--geom", required=True)
    m.add_argument("--mlp-mult", type=float, default=1.0)
    m.add_argument("--name", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--epochs", type=int, default=100)
    m.add_argument("--lr", type=float, default=5e-4)
    m.add_argument("--seed", type=int, default=1)
    m.add_argument("--init", default="")
    m.add_argument("--stop-at", type=int, default=0)
    m.add_argument("--stop-step", type=int, default=0)
    m.add_argument("--evals", default="")
    m.add_argument("--keep-every", type=int, default=1000)
    m.add_argument("--log-every", type=int, default=16)
    m.add_argument("--set", default="")
    p = sp.add_parser("params")
    p.add_argument("--geom", required=True)
    p.add_argument("--mlp-mult", type=float, default=1.0)
    a = ap.parse_args()
    {"mk": cmd_mk, "params": cmd_params}[a.cmd](a)


if __name__ == "__main__":
    main()
