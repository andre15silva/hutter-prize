#!/usr/bin/env python3
"""mlp_resize.py: change the MLP width (d_mlp) of a cmix-neif 2.0 training state, function-preserving when widening.

    mlp_resize.py widen <in.tch> <out.tch> --d-new N [--seed S] [--init random|copy] [--opt in.pt out.pt] [--meta m.json]
    mlp_resize.py prune <in.tch> <out.tch> --d-new N --saliency sal.npz [--opt in.pt out.pt] [--meta m.json]
    mlp_resize.py check <parent.tch> <child.tch> [--meta m.json] [--build]
    mlp_resize.py graft <rx7q state dir> <out state dir> --d-new N [--saliency sal.npz] [--seed S]

The model's MLP (pysrc/model.py class MLP, one per block, no bias): h = relu(x @ up.T)^2, y = h @ down.T with
  blocks.L.mlp.up.weight   (d_mlp, d_model)   one ROW per unit
  blocks.L.mlp.down.weight (d_model, d_mlp)   one COLUMN per unit
and, in strict/QAT states, per-unit tensors blocks.L.mlp.up.quantize_weight.{scale,qrow} (d_mlp,). Everything else
(down's per-output-row scales, the activation scales of shape (1,), every non-MLP tensor) does not depend on d_mlp.

widen: new units get up rows with random directions and the median row norm of the existing up rows of that layer
  ("random"), or copies of randomly chosen existing rows plus 10 % noise ("copy"); their down COLUMNS ARE ZERO, so
  y is unchanged exactly (0 * h = 0 for every finite h), at any precision. Per-unit quantizer tensors of new units:
  scale = max|row| / 7, qrow = 7 (the int4 grid of the shipped model), so the strict fp32 path is preserved as well.
  --opt pads Muon momentum buffers (up rows / down columns) with zeros, for a resume from a mid-run state.
prune: keeps the N units with the largest saliency per layer (uniform width: d_mlp is one config value), in their
  original order. Saliency = harness/gpu/growth/fisher_units.py (Fisher/Taylor: E_mb[(sum_t g_t,i a_t,i)^2]).
check: invariants (shapes, untouched tensors bit-equal, kept units bit-equal, new down columns exactly zero) and with
  --build a strict load into rx3.build_model(d_mlp = child width) + arch.install on the CPU (no forward: the model
  has no CPU path).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

import numpy as np
import torch

UP = re.compile(r"^blocks\.(\d+)\.mlp\.up\.weight$")
UNIT_KEYS = ("mlp.up.weight", "mlp.up.quantize_weight.scale", "mlp.up.quantize_weight.qrow", "mlp.down.weight")


def layers_and_width(sd):
    ls = sorted(int(m.group(1)) for k in sd for m in [UP.match(k)] if m)
    ws = {sd["blocks.%d.mlp.up.weight" % l].shape[0] for l in ls}
    assert ls and len(ws) == 1, ("expected one MLP width", ws)
    return ls, ws.pop()


def unit_axis(key):
    """axis along which tensor `key` is indexed by MLP unit, or None"""
    if key.endswith("mlp.down.weight"):
        return 1
    if key.endswith(("mlp.up.weight", "mlp.up.quantize_weight.scale", "mlp.up.quantize_weight.qrow")):
        return 0
    return None


def guard_unhandled(sd, d_old):
    """no other MLP tensor may carry a d_mlp-sized axis (would mean a tensor this tool does not know)"""
    for k, v in sd.items():
        if ".mlp." in k and unit_axis(k) is None and torch.is_tensor(v) and d_old in tuple(v.shape):
            raise SystemExit("unhandled MLP tensor with a d_mlp axis: %s %s" % (k, tuple(v.shape)))


def widen_sd(sd, d_new, seed, init, scale=1.0):
    ls, d_old = layers_and_width(sd)
    assert d_new > d_old, (d_new, d_old)
    guard_unhandled(sd, d_old)
    g = torch.Generator().manual_seed(seed)
    out = dict(sd)
    n_add = d_new - d_old
    info = {}
    for l in ls:
        p = "blocks.%d." % l
        up = sd[p + "mlp.up.weight"]
        upf = up.float()
        norms = upf.norm(dim=1)
        live = norms > 0
        med = float(norms[live].median()) if live.any() else 1.0
        if init == "random":
            r = torch.randn(n_add, up.shape[1], generator=g)
            r = r / r.norm(dim=1, keepdim=True) * med * scale
        elif init == "copy":
            src = torch.nonzero(live).flatten()
            pick = src[torch.randint(len(src), (n_add,), generator=g)]
            base = upf[pick]
            noise = torch.randn(base.shape, generator=g)
            noise = noise / noise.norm(dim=1, keepdim=True) * base.norm(dim=1, keepdim=True) * 0.1
            r = (base + noise) * scale
        else:
            raise SystemExit("unknown init " + init)
        out[p + "mlp.up.weight"] = torch.cat([up, r.to(up.dtype)], 0).contiguous()
        dn = sd[p + "mlp.down.weight"]
        out[p + "mlp.down.weight"] = torch.cat([dn, torch.zeros(dn.shape[0], n_add, dtype=dn.dtype)], 1).contiguous()
        k = p + "mlp.up.quantize_weight.scale"
        if k in sd:
            s_new = (r.abs().amax(1) / 7.0).to(sd[k].dtype)
            out[k] = torch.cat([sd[k], s_new], 0).contiguous()
        k = p + "mlp.up.quantize_weight.qrow"
        if k in sd:
            out[k] = torch.cat([sd[k], torch.full((n_add,), 7.0, dtype=sd[k].dtype)], 0).contiguous()
        info[l] = {"median_up_row_norm": med}
    return out, {"op": "widen", "d_old": d_old, "d_new": d_new, "seed": seed, "init": init, "scale": scale, "layers": ls,
                 "kept": {str(l): list(range(d_old)) for l in ls}, "per_layer": {str(l): v for l, v in info.items()}}


def prune_sd(sd, d_new, sal_path):
    ls, d_old = layers_and_width(sd)
    assert d_new < d_old, (d_new, d_old)
    guard_unhandled(sd, d_old)
    sal = np.load(sal_path)
    out = dict(sd)
    kept, stats = {}, {}
    for l in ls:
        s = np.asarray(sal["L%d" % l], dtype=np.float64)
        assert s.shape == (d_old,), (l, s.shape)
        order = np.argsort(-s, kind="stable")
        keep = np.sort(order[:d_new])
        kept[str(l)] = keep.tolist()
        tot = s.sum()
        stats[str(l)] = {"saliency_removed_frac": float(s[order[d_new:]].sum() / tot) if tot > 0 else None,
                         "n_zero_saliency": int((s == 0).sum())}
        idx = torch.as_tensor(keep, dtype=torch.long)
        for suffix in UNIT_KEYS:
            k = "blocks.%d.%s" % (l, suffix)
            if k in sd:
                out[k] = sd[k].index_select(unit_axis(k), idx).contiguous()
    return out, {"op": "prune", "d_old": d_old, "d_new": d_new, "saliency": os.path.abspath(sal_path),
                 "layers": ls, "kept": kept, "per_layer": stats}


def resize_opt(opt_in, opt_out, meta):
    """Muon momentum buffers of the MLP matrices: rows (up) / columns (down) follow the units; new units get 0.
    Muon's parameters are model.blocks' 2-D tensors in block order (pysrc/optimizer.make_optimizers), so the k-th
    buffer of shape (d_old, d_model) belongs to layer k's up and the k-th (d_model, d_old) to layer k's down
    (d_model 192 != d_old). AdamW holds no MLP tensor."""
    o = torch.load(opt_in, map_location="cpu", weights_only=False)
    d_old, d_new = meta["d_old"], meta["d_new"]
    ls = meta["layers"]
    st = o["second_order"]["state"]
    order = sorted(st.keys(), key=int) if all(isinstance(k, int) or str(k).isdigit() for k in st) else list(st.keys())
    ups = [k for k in order if "momentum_buffer" in st[k] and st[k]["momentum_buffer"].dim() == 2
           and st[k]["momentum_buffer"].shape[0] == d_old and st[k]["momentum_buffer"].shape[1] != d_old]
    downs = [k for k in order if "momentum_buffer" in st[k] and st[k]["momentum_buffer"].dim() == 2
             and st[k]["momentum_buffer"].shape[1] == d_old and st[k]["momentum_buffer"].shape[0] != d_old]
    assert len(ups) == len(ls) and len(downs) == len(ls), ("unexpected Muon state", len(ups), len(downs), len(ls))
    for l, ku, kd in zip(ls, ups, downs):
        mu, md = st[ku]["momentum_buffer"], st[kd]["momentum_buffer"]
        if meta["op"] == "widen":
            st[ku]["momentum_buffer"] = torch.cat([mu, torch.zeros(d_new - d_old, mu.shape[1], dtype=mu.dtype)], 0)
            st[kd]["momentum_buffer"] = torch.cat([md, torch.zeros(md.shape[0], d_new - d_old, dtype=md.dtype)], 1)
        else:
            idx = torch.as_tensor(meta["kept"][str(l)], dtype=torch.long)
            st[ku]["momentum_buffer"] = mu.index_select(0, idx).contiguous()
            st[kd]["momentum_buffer"] = md.index_select(1, idx).contiguous()
    torch.save(o, opt_out)
    return {"opt_in": os.path.abspath(opt_in), "opt_out": os.path.abspath(opt_out), "muon_mlp_buffers": 2 * len(ls)}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(parent_p, child_p, meta_p, build):
    P = torch.load(parent_p, map_location="cpu", weights_only=True)
    C = torch.load(child_p, map_location="cpu", weights_only=True)
    ls, d_old = layers_and_width(P)
    ls2, d_new = layers_and_width(C)
    assert ls == ls2
    meta = json.load(open(meta_p)) if meta_p else None
    errs = []
    if set(P) != set(C):
        errs.append("key sets differ: %s" % sorted(set(P) ^ set(C))[:10])
    for k in P:
        if k not in C:
            continue
        ax = unit_axis(k)
        if ax is None:
            if not torch.equal(P[k], C[k]):
                errs.append("changed non-MLP-unit tensor " + k)
            continue
        if C[k].shape[ax] != d_new or (C[k].dim() == 2 and C[k].shape[1 - ax] != P[k].shape[1 - ax]):
            errs.append("bad shape %s %s" % (k, tuple(C[k].shape)))
            continue
        l = int(k.split(".")[1])
        kept = meta["kept"][str(l)] if meta else list(range(min(d_old, d_new)))
        if d_new > d_old:
            if not torch.equal(C[k].narrow(ax, 0, d_old), P[k]):
                errs.append("old units changed in " + k)
            if k.endswith("mlp.down.weight") and bool(C[k].narrow(1, d_old, d_new - d_old).ne(0).any()):
                errs.append("new down columns not zero in " + k)
            if k.endswith("mlp.up.weight") and not bool(torch.isfinite(C[k]).all()):
                errs.append("non-finite new up rows in " + k)
        else:
            idx = torch.as_tensor(kept, dtype=torch.long)
            if not torch.equal(C[k], P[k].index_select(ax, idx)):
                errs.append("kept units differ in " + k)
    n_p = sum(v.numel() for k, v in P.items() if not k.endswith(".qrow"))
    n_c = sum(v.numel() for k, v in C.items() if not k.endswith(".qrow"))
    res = {"parent": os.path.abspath(parent_p), "child": os.path.abspath(child_p), "d_old": d_old, "d_new": d_new,
           "n_layers": len(ls), "params_parent": n_p, "params_child": n_c, "errors": errs}
    if build:
        res["build"] = build_load(child_p, d_new)
        if not res["build"].get("ok"):
            errs.append("build/load failed")
    res["ok"] = not errs
    print(json.dumps(res, indent=1))
    return res["ok"]


def build_load(path, d_mlp):
    """rx3.build_model + arch.install exactly as rx7q/rx3a do, on the CPU, then a strict load_state_dict"""
    t3 = os.environ.get("HP_T3")
    assert t3 and os.environ.get("TFT_TREE"), "source harness/gpu/train_env.sh first"
    sys.path.insert(0, os.path.join(t3, "tree"))
    os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
    import rx3  # noqa: E402
    import arch  # noqa: E402
    cfgj = json.load(open(os.path.join(t3, "chain", "01_b1_bf16.json")))
    cfgj["overrides"]["d_mlp"] = int(d_mlp)
    phase = "fp32" if any(k.endswith("quantize_weight.scale") for k in torch.load(path, map_location="cpu",
                                                                                  weights_only=True)) else "bf16"
    raw, cfg = rx3.build_model(cfgj, phase, torch.device("cpu"), False)
    arch.install(raw, cfg, cfgj["arch"], False)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.endswith(".qrow")}
    r = raw.load_state_dict(sd, strict=False)
    shapes_ok = all(raw.state_dict()[k].shape == v.shape for k, v in sd.items() if k in raw.state_dict())
    return {"ok": not r.missing_keys and not r.unexpected_keys and shapes_ok, "phase": phase, "d_mlp_cfg": cfg.d_mlp,
            "missing": r.missing_keys[:10], "unexpected": r.unexpected_keys[:10],
            "model_params": sum(p.numel() for p in raw.parameters())}


def graft(src_dir, dst_dir, d_new, seed, init, sal):
    """a resumable rx7q state (dir with model.tch, opt.pt, state.json) at another MLP width: model and Muon moments
    resized, state.json kept (step, epoch, plan) with new hashes. rx7q resumes it when the arm's config equals the
    source run's config except overrides.d_mlp and lists "overrides" in plan_transition."""
    os.makedirs(dst_dir, exist_ok=True)
    sd = torch.load(os.path.join(src_dir, "model.tch"), map_location="cpu", weights_only=True)
    ls, d_old = layers_and_width(sd)
    if d_new > d_old:
        out, meta = widen_sd(sd, d_new, seed, init)
    else:
        out, meta = prune_sd(sd, d_new, sal)
    torch.save(out, os.path.join(dst_dir, "model.tch"))
    meta["opt"] = resize_opt(os.path.join(src_dir, "opt.pt"), os.path.join(dst_dir, "opt.pt"), meta)
    st = json.load(open(os.path.join(src_dir, "state.json")))
    st["sha256_model.tch"] = sha(os.path.join(dst_dir, "model.tch"))
    st["sha256_opt.pt"] = sha(os.path.join(dst_dir, "opt.pt"))
    st["grafted_from"] = os.path.abspath(src_dir)
    json.dump(st, open(os.path.join(dst_dir, "state.json"), "w"), indent=1)
    meta.update(graft_src=os.path.abspath(src_dir), step=st.get("step"), epoch=st.get("epoch"))
    json.dump(meta, open(os.path.join(dst_dir, "resize.json"), "w"), indent=1)
    print("graft: %s (epoch %s step %s) -> %s at d_mlp %d" % (src_dir, st.get("epoch"), st.get("step"), dst_dir, d_new))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("op", choices=["widen", "prune", "check", "graft"])
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--d-new", type=int)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--init", default="random", choices=["random", "copy"])
    ap.add_argument("--scale", type=float, default=1.0, help="widen: new up-row norm = scale x median row norm")
    ap.add_argument("--saliency")
    ap.add_argument("--opt", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--meta")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.op == "check":
        sys.exit(0 if check(a.inp, a.out, a.meta, a.build) else 1)
    if a.op == "graft":
        graft(a.inp, a.out, a.d_new, a.seed, a.init, a.saliency)
        return
    sd = torch.load(a.inp, map_location="cpu", weights_only=True)
    if a.op == "widen":
        out, meta = widen_sd(sd, a.d_new, a.seed, a.init, a.scale)
    else:
        assert a.saliency, "--saliency required"
        out, meta = prune_sd(sd, a.d_new, a.saliency)
    torch.save(out, a.out)
    meta.update(inp=os.path.abspath(a.inp), out=os.path.abspath(a.out), sha256_in=sha(a.inp), sha256_out=sha(a.out),
                params_in=sum(v.numel() for k, v in sd.items() if not k.endswith(".qrow")),
                params_out=sum(v.numel() for k, v in out.items() if not k.endswith(".qrow")))
    if a.opt:
        meta["opt"] = resize_opt(a.opt[0], a.opt[1], meta)
    mp = a.meta or (a.out + ".json")
    json.dump(meta, open(mp, "w"), indent=1)
    print("%s: d_mlp %d -> %d, params %d -> %d, meta %s" % (a.op, meta["d_old"], meta["d_new"], meta["params_in"],
                                                           meta["params_out"], mp))


if __name__ == "__main__":
    main()
