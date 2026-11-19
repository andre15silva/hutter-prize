#!/usr/bin/env python3
"""tie08.py - slot 08, family "compute for parameters": weight-tied (looped) transformer layers.

Layouts (layer pairs whose large matrices become ONE parameter; everything 1-D or small stays per layer):
  T2   l <-> l+8 for l in 0..7  (the 8-layer stack [KDA,KDA,KDA,attn]x2 runs twice)
  T2M  as T2 but only mlp.up / mlp.down are tied
  T4   l <-> l mod 4 for all l   (one group of 4 layers runs four times)
Tied = every 2-D tensor of the block with >= 4096 elements (q/k/v/o projections, KDA gate up/down, MLP up/down):
exactly the int4 matrices of the container. Convolutions, beta, dt_bias, decay, norm gate, value-embedding
coefficients and the AttnRes queries stay per layer.

Subcommands
  bytes  <tensors.tsv of slot 03>          exact container bytes removed per layout and the break-even dCE
  init   <warm.tch> <out.tch> --layout L   tied start state: MLP units of each partner aligned to the anchor
                                           (greedy matching on up-row + down-column cosine), then averaged; other
                                           tied matrices averaged; partners get identical copies (so the file loads
                                           strictly into the untied model and evaluates with the unmodified rx3a.py)
  sim    <warm.tch> --layout L             how similar the partners are (aligned cosine), a measure of init damage
  check  <workdir>                         CPU test: build, tie, optimizer step keeps partners identical, roundtrip
As a module: tie_parameters(raw, layout) makes partner parameters the same nn.Parameter (call after load_init,
before optimizers / DDP).
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

NL = 16


def pairs(layout):
    if layout in ("T2", "T2M"):
        return [(l, l + 8) for l in range(8)]
    if layout == "T4":
        return [(l % 4, l) for l in range(4, 16)]
    raise SystemExit("unknown layout " + layout)


def is_tied_name(sub, numel, ndim, layout):
    if ndim != 2 or numel < 4096:
        return False
    if layout == "T2M":
        return sub.startswith("mlp.")
    return True


# ---------------------------------------------------------------- bytes
def cmd_bytes(a):
    rows = list(csv.DictReader(open(a.tsv), delimiter="\t"))
    total = sum(float(r["head_bytes"] or 0) + float(r["value_bytes"] or 0) for r in rows)
    out = {}
    for L in ("T2M", "T2", "T4"):
        partners = {b for _, b in pairs(L)}
        rem = 0.0
        npar = 0
        for r in rows:
            m = re.match(r"blocks\.(\d+)\.(.*)", r["name"])
            if not m or int(m.group(1)) not in partners:
                continue
            sub = m.group(2)
            base = sub
            if sub.endswith(".weight.q"):
                base = sub[:-2]
            elif sub.endswith(".weight.scale"):
                base = sub[:-6]
            else:
                continue          # quantize_activation.scale and f32 side tensors stay per layer
            shape = [int(x) for x in r["shape"].split("x")]
            if sub.endswith(".weight.q"):
                numel = int(r["params"])
                if not is_tied_name(base, numel, 2, L):
                    continue
                npar += numel
            else:
                # the row scales go with their matrix
                qrow = [x for x in rows if x["name"] == r["name"][:-6] + ".q"]
                if not qrow or not is_tied_name(base, int(qrow[0]["params"]), 2, L):
                    continue
            rem += float(r["head_bytes"] or 0) + float(r["value_bytes"] or 0)
        # proxy of slot 03: dS = 0.93 dCE N/8 + 2 dC, N = 487,298,491
        be = 2 * rem / (0.93 * 487298491 / 8)
        out[L] = {"params_removed": npar, "container_bytes_removed": round(rem), "S_bytes_removed": round(2 * rem),
                  "break_even_dCE_bits_per_token": round(be, 4)}
    print(json.dumps({"container_total_from_table": round(total), "layouts": out}, indent=1))


# ---------------------------------------------------------------- init / sim
def greedy_match(S):
    """S[i, j] similarity of anchor unit i and partner unit j -> perm with perm[i] = partner unit for anchor i"""
    n = S.shape[0]
    order = np.argsort(-S, axis=None)
    ra = np.zeros(n, bool)
    rb = np.zeros(n, bool)
    perm = -np.ones(n, np.int64)
    k = 0
    for idx in order:
        i, j = divmod(int(idx), n)
        if ra[i] or rb[j]:
            continue
        perm[i] = j
        ra[i] = rb[j] = True
        k += 1
        if k == n:
            break
    return perm


def unit(x, axis):
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-12)


def mlp_align(sd, a, b):
    ua = sd["blocks.%d.mlp.up.weight" % a].float().numpy()
    ub = sd["blocks.%d.mlp.up.weight" % b].float().numpy()
    da = sd["blocks.%d.mlp.down.weight" % a].float().numpy()
    db = sd["blocks.%d.mlp.down.weight" % b].float().numpy()
    S = unit(ua, 1) @ unit(ub, 1).T + unit(da, 0).T @ unit(db, 0)
    perm = greedy_match(S)
    cos_up = float(np.mean(np.sum(unit(ua, 1) * unit(ub[perm], 1), 1)))
    cos_dn = float(np.mean(np.sum(unit(da, 0) * unit(db[:, perm], 0), 0)))
    base = float(np.mean(np.abs(unit(ua, 1) @ unit(ub, 1).T)))
    return perm, cos_up, cos_dn, base


def cmd_sim_init(a, write):
    import torch
    sd = torch.load(a.warm, map_location="cpu", weights_only=True)
    sd = {k: v.clone() for k, v in sd.items()}
    report = []
    groups = {}
    for anc, par in pairs(a.layout):
        groups.setdefault(anc, []).append(par)
    for anc, pars in groups.items():
        for par in pars:
            perm, cu, cd, base = mlp_align(sd, anc, par)
            if a.layout != "T2M" or True:
                pass
            # aligned partner (MLP units permuted; the function of the partner layer is unchanged by the permutation)
            sd["blocks.%d.mlp.up.weight" % par] = sd["blocks.%d.mlp.up.weight" % par][perm]
            sd["blocks.%d.mlp.down.weight" % par] = sd["blocks.%d.mlp.down.weight" % par][:, perm]
            cos_other = {}
            for k in list(sd):
                m = re.match(r"blocks\.%d\.(.*)" % anc, k)
                if not m:
                    continue
                sub = m.group(1)
                v = sd[k]
                kp = "blocks.%d.%s" % (par, sub)
                if not is_tied_name(sub, v.numel(), v.dim(), a.layout) or kp not in sd or sd[kp].shape != v.shape:
                    continue
                if not sub.startswith("mlp."):
                    x, y = v.float().flatten(), sd[kp].float().flatten()
                    cos_other[sub] = round(float(x @ y / (x.norm() * y.norm() + 1e-12)), 4)
            report.append({"anchor": anc, "partner": par, "mlp_aligned_cos_up": round(cu, 4),
                           "mlp_aligned_cos_down": round(cd, 4), "mlp_unaligned_mean_abs_cos_up": round(base, 4),
                           "other_matrices_cos": cos_other})
        if write:
            members = [anc] + pars
            for k in list(sd):
                m = re.match(r"blocks\.%d\.(.*)" % anc, k)
                if not m:
                    continue
                sub = m.group(1)
                v = sd[k]
                if not is_tied_name(sub, v.numel(), v.dim(), a.layout):
                    continue
                keys = ["blocks.%d.%s" % (l, sub) for l in members]
                if any(kk not in sd or sd[kk].shape != v.shape for kk in keys):
                    raise SystemExit("partner tensor missing or of another shape: %s" % keys)
                avg = sum(sd[kk].float() for kk in keys) / len(keys)
                # keep the anchor's per-row norms (an average of weakly related rows is shorter)
                if v.dim() == 2:
                    ax = 1
                    n0 = sum(sd[kk].float().norm(dim=ax, keepdim=True) for kk in keys) / len(keys)
                    avg = avg * (n0 / (avg.norm(dim=ax, keepdim=True) + 1e-12))
                for kk in keys:
                    sd[kk] = avg.to(v.dtype).clone()
    print(json.dumps({"layout": a.layout, "pairs": report}, indent=1))
    if write:
        torch.save(sd, a.out)
        meta = {"layout": a.layout, "warm": a.warm, "pairs": pairs(a.layout), "report": report}
        json.dump(meta, open(a.out + ".json", "w"), indent=1)
        print("wrote", a.out)


# ---------------------------------------------------------------- module API
def tie_parameters(raw, layout, verbose=True):
    """make partner parameters the identical nn.Parameter (values of the anchor are kept)"""
    import torch
    n = 0
    saved = 0
    for anc, par in pairs(layout):
        A = raw.blocks[anc]
        B = raw.blocks[par]
        pa = dict(A.named_parameters())
        for name, p in list(B.named_parameters()):
            if name not in pa or not is_tied_name(name, p.numel(), p.dim(), layout) or pa[name].shape != p.shape:
                continue
            if pa[name] is p:
                continue
            mod = B
            parts = name.split(".")
            for q in parts[:-1]:
                mod = getattr(mod, q)
            with torch.no_grad():
                if not torch.equal(pa[name].data, p.data):
                    raise RuntimeError("tie: %s of blocks %d and %d differ (start from a tied init)" % (name, anc, par))
            setattr(mod, parts[-1], pa[name])
            n += 1
            saved += p.numel()
    if verbose:
        print("tie08: layout %s, %d tensors shared, %d parameters removed, %d unique parameters now"
              % (layout, n, saved, sum(p.numel() for p in raw.parameters())), flush=True)
    return n, saved


# ---------------------------------------------------------------- check (CPU)
def cmd_check(a):
    import torch
    sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
    import rx3
    import arch
    from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig, make_optimizers
    os.makedirs(a.workdir, exist_ok=True)
    warm = os.path.join(os.environ["HP_TRAIN"], "state", "neif2-shipped", "warm_bf16.tch")
    cfgj = json.load(open(os.path.join(os.environ["HP_T3"], "chain", "01_b1_bf16.json")))
    fails = []
    for L in ("T2", "T2M", "T4"):
        init = os.path.join(a.workdir, "init_%s.tch" % L)
        cmd_sim_init(argparse.Namespace(warm=warm, out=init, layout=L), True)
        raw, cfg = rx3.build_model(cfgj, "bf16", torch.device("cpu"), False)
        arch.install(raw, cfg, cfgj["arch"], False)
        rx3.load_init(raw, init, True, torch.device("cpu"), False)
        n0 = sum(p.numel() for p in raw.parameters())
        n, saved = tie_parameters(raw, L)
        n1 = sum(p.numel() for p in raw.parameters())
        if n1 != n0 - saved or n == 0:
            fails.append("%s: parameter count %d -> %d, saved %d" % (L, n0, n1, saved))
        import fastmuon
        fastmuon.install(verbose=False)
        make_optimizers.__globals__["Muon"] = fastmuon.FastMuon
        opts = make_optimizers(raw, OptimizerConfig(
            learning_rate_multiplier_schedule=lambda f: 1.0,
            second_order_config=MuonConfig(base_learning_rate=5e-4, weight_decay=0.1, momentum=0.95,
                                           adjust_lr_fn="match_rms_adamw"),
            adamw_config=AdamWConfig(base_learning_rate=5e-4, weight_decay=0.01, betas=(0.95, 0.99))))
        g = torch.Generator().manual_seed(0)
        for p in raw.parameters():
            p.grad = torch.randn(p.shape, generator=g)
        before = {k: v.clone() for k, v in raw.state_dict().items()}
        opts.second_order.step()
        opts.adamw.step()
        sd = raw.state_dict()
        moved = sum(int(not torch.equal(before[k], sd[k])) for k in sd)
        for anc, par in pairs(L):
            for k in sd:
                m = re.match(r"blocks\.%d\.(.*)" % anc, k)
                if m and is_tied_name(m.group(1), sd[k].numel(), sd[k].dim(), L):
                    if not torch.equal(sd[k], sd["blocks.%d.%s" % (par, m.group(1))]):
                        fails.append("%s: %s differs from partner after a step" % (L, k))
        p_out = os.path.join(a.workdir, "step_%s.tch" % L)
        torch.save(sd, p_out)
        raw2, cfg2 = rx3.build_model(cfgj, "bf16", torch.device("cpu"), False)
        arch.install(raw2, cfg2, cfgj["arch"], False)
        raw2.load_state_dict(torch.load(p_out, map_location="cpu", weights_only=True), strict=True)   # untied eval model
        raw3, cfg3 = rx3.build_model(cfgj, "bf16", torch.device("cpu"), False)
        arch.install(raw3, cfg3, cfgj["arch"], False)
        tie_parameters_loaded = None
        rx3.load_init(raw3, p_out, True, torch.device("cpu"), False)
        tie_parameters(raw3, L, verbose=False)                                                      # resume path
        if any(not torch.equal(x, y) for x, y in zip(raw3.state_dict().values(), sd.values())):
            fails.append("%s: resume roundtrip differs" % L)
        print("%s ok so far: %d tensors moved by one step, %d unique params" % (L, moved, n1), flush=True)
    print(json.dumps({"ok": not fails, "fails": fails}, indent=1))
    sys.exit(1 if fails else 0)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("bytes"); b.add_argument("tsv")
    i = sp.add_parser("init"); i.add_argument("warm"); i.add_argument("out"); i.add_argument("--layout", default="T2")
    s = sp.add_parser("sim"); s.add_argument("warm"); s.add_argument("--layout", default="T2")
    c = sp.add_parser("check"); c.add_argument("workdir")
    a = ap.parse_args()
    if a.cmd == "bytes":
        cmd_bytes(a)
    elif a.cmd == "init":
        cmd_sim_init(a, True)
    elif a.cmd == "sim":
        a.out = None
        cmd_sim_init(a, False)
    else:
        cmd_check(a)


if __name__ == "__main__":
    main()
