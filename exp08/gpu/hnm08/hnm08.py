#!/usr/bin/env python3
"""hnm08.py - slot 08: hashed n-gram memory, i.e. unique parameters at near-zero inference compute.

Two hashed tables on the input side of the transformer, added to the token row like the shipped predecessor term:
  H3: key (tok, prev1, prev2)              -> K rows x D
  H5: key (tok, prev1, prev2, prev3, prev4)  -> K rows x D
then ONE projection 2D -> d_model, initialised to zero (function-preserving: the start state computes exactly the
parent's function). prev1/prev2 come from the packed input row (zpaket); prev3/prev4 are the prev2 fields of rows t-1
and t-2, valid only if the row in between has a real predecessor (else the edge mark), so nothing leaks across
documents (pieces of documents longer than 2^17 rows are the only exception; there are none on the full package).
Cost in the engine: two table reads and a 32x192 int4 projection per row (~6k MACs of ~8.6M): negligible time.
Cost in bytes: 2*K*D int4 weights in the container, paid twice.

Subcommands:
  init <warm.tch> <out.tch> --k K --d D   the parent state plus the new tensors (projection zero), loads strictly
  check <workdir>                         CPU test: function preservation, masking, optimizer step, strict load
Module API: install(raw, cfg, k, d) after rx3.build_model and before load_init.
"""
import argparse
import json
import os
import sys

GOLD = -7046029254386353131  # 0x9E3779B97F4A7C15 as int64


def install(raw, cfg, k, d, verbose=True):
    import torch
    import types
    from pysrc.model import CastedEmbedding, CastedLinear
    from zctx import zpaket
    emb = raw.embedding
    dev = emb.weight.device
    emb.hnm_k = int(k)
    emb.hnm_bits = int(k).bit_length() - 1
    assert (1 << emb.hnm_bits) == emb.hnm_k, "K must be a power of two"
    emb.hnm_table3 = CastedEmbedding(k, d, cfg.embedding_init, cfg.embedding_quantization, cfg).to(dev)
    emb.hnm_table5 = CastedEmbedding(k, d, cfg.embedding_init, cfg.embedding_quantization, cfg).to(dev)
    emb.hnm_projection = CastedLinear(2 * d, cfg.d_model, "zero", cfg.prior_embedding_quantization, cfg).to(dev)
    emb.hnm_edge = int(zpaket.edge_marker(cfg.vocabulary_size))
    emb.hnm_d = int(d)
    orig = emb.forward

    def forward(self, x, initialize_scales):
        out = orig(x, initialize_scales)
        f = hnm_features(self, x, initialize_scales).to(self.cfg.activation_dtype)
        return out + self.hnm_projection(f, initialize_scales=initialize_scales)

    emb.forward = types.MethodType(forward, emb)
    n = 2 * k * d + 2 * d * cfg.d_model
    if verbose:
        print("hnm08: hashed n-gram memory K=%d D=%d: %d new parameters" % (k, d, n), flush=True)
    return n


def hnm_ids(emb, x):
    import torch
    from zctx import zpaket
    s = zpaket.shifts(emb.x)
    M = zpaket.TOKEN_MASK
    tok = x & M
    p1 = (x >> s["last"]) & M
    p2 = (x >> (s["last"] + zpaket.TOKEN_BITS)) & M
    E = emb.hnm_edge
    p2_prev = torch.roll(p2, 1, dims=-1)
    p3 = torch.where(p2 != E, p2_prev, torch.full_like(p2, E))
    p2_prev2 = torch.roll(p2, 2, dims=-1)
    p4 = torch.where(p3 != E, p2_prev2, torch.full_like(p2, E))
    k3 = tok | (p1 << 8) | (p2 << 16) | (1 << 40)
    k5 = tok | (p1 << 8) | (p2 << 16) | (p3 << 24) | (p4 << 32)
    sh = 64 - emb.hnm_bits
    i3 = ((k3 * GOLD) >> sh) & (emb.hnm_k - 1)
    i5 = ((k5 * GOLD) >> sh) & (emb.hnm_k - 1)
    return i3, i5, (tok, p1, p2, p3, p4)


def hnm_features(emb, x, initialize_scales):
    import torch
    i3, i5, _ = hnm_ids(emb, x)
    r3 = emb.hnm_table3(i3, initialize_scales=initialize_scales)
    r5 = emb.hnm_table5(i5, initialize_scales=initialize_scales)
    return torch.cat([r3, r5], dim=-1)


def _setup_tree():
    sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))


def cmd_init(a):
    import torch
    _setup_tree()
    import rx3
    import arch
    cfgj = json.load(open(os.path.join(os.environ["HP_T3"], "chain", "01_b1_bf16.json")))
    raw, cfg = rx3.build_model(cfgj, "bf16", torch.device("cpu"), False)
    install(raw, cfg, a.k, a.d)
    arch.install(raw, cfg, cfgj["arch"], False)
    sd = torch.load(a.warm, map_location="cpu", weights_only=True)
    res = raw.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, res.unexpected_keys
    assert all(k.startswith("embedding.hnm_") for k in res.missing_keys), res.missing_keys
    torch.manual_seed(a.seed)
    full = raw.state_dict()
    out = dict(sd)
    for k2 in res.missing_keys:
        out[k2] = full[k2].clone()
    assert float(out["embedding.hnm_projection.weight"].abs().max()) == 0.0
    torch.save(out, a.out)
    json.dump({"k": a.k, "d": a.d, "new": res.missing_keys, "warm": a.warm}, open(a.out + ".json", "w"), indent=1)
    print("wrote", a.out, "new tensors", res.missing_keys)


def cmd_check(a):
    import numpy as np
    import torch
    _setup_tree()
    import rx3
    import arch
    from zctx import zpaket
    from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig, make_optimizers
    os.makedirs(a.workdir, exist_ok=True)
    fails = []
    warm = os.path.join(os.environ["HP_TRAIN"], "state", "neif2-shipped", "warm_bf16.tch")
    init = os.path.join(a.workdir, "hnm_init.tch")
    cmd_init(argparse.Namespace(warm=warm, out=init, k=a.k, d=a.d, seed=0))
    cfgj = json.load(open(os.path.join(os.environ["HP_T3"], "chain", "01_b1_bf16.json")))
    ref, cfg0 = rx3.build_model(cfgj, "bf16", torch.device("cpu"), False)
    arch.install(ref, cfg0, cfgj["arch"], False)
    rx3.load_init(ref, warm, True, torch.device("cpu"), False)
    raw, cfg = rx3.build_model(cfgj, "bf16", torch.device("cpu"), False)
    install(raw, cfg, a.k, a.d)
    arch.install(raw, cfg, cfgj["arch"], False)
    rx3.load_init(raw, init, True, torch.device("cpu"), False)
    # two packed documents back to back (as a micro-batch packs them)
    rs = np.random.default_rng(0)
    docs = [rs.integers(0, 208, size=n) for n in (7, 12)]
    zpaket._V_FOR_SENTINEL["v"] = cfg.vocabulary_size
    packed = np.concatenate([zpaket.pack(t, np.full(len(t), 208), np.zeros(len(t), np.int64)) for t in docs])
    x = torch.as_tensor(packed)[None]
    from pysrc.model import InitializeScales
    isc = InitializeScales(None, None)
    with torch.no_grad():
        o_ref = ref.embedding(x, initialize_scales=isc)
        o_new = raw.embedding(x, initialize_scales=isc)
    if not torch.equal(o_ref, o_new):
        fails.append("not function-preserving: max diff %g" % float((o_ref - o_new).abs().max()))
    _, _, (tok, p1, p2, p3, p4) = hnm_ids(raw.embedding, x)
    E = raw.embedding.hnm_edge
    flat = np.concatenate(docs)
    starts = [0, 7]
    for t in range(len(flat)):
        doc = 0 if t < 7 else 1
        pos = t - starts[doc]
        want = [flat[t - j] if pos >= j else E for j in (1, 2, 3, 4)]
        got = [int(v[0, t]) for v in (p1, p2, p3, p4)]
        if want != got:
            fails.append("row %d: predecessors %s want %s" % (t, got, want))
    import fastmuon
    fastmuon.install(verbose=False)
    make_optimizers.__globals__["Muon"] = fastmuon.FastMuon
    opts = make_optimizers(raw, OptimizerConfig(
        learning_rate_multiplier_schedule=lambda f: 1.0,
        second_order_config=MuonConfig(base_learning_rate=5e-4, weight_decay=0.1, momentum=0.95,
                                       adjust_lr_fn="match_rms_adamw"),
        adamw_config=AdamWConfig(base_learning_rate=5e-4, weight_decay=0.01, betas=(0.95, 0.99))))
    ids_adamw = {id(p) for g in opts.adamw.param_groups for p in g["params"]}
    for n_, p in raw.named_parameters():
        if n_.startswith("embedding.hnm_") and id(p) not in ids_adamw:
            fails.append("%s not in AdamW" % n_)
    out = raw.embedding(x, initialize_scales=isc)
    out.float().pow(2).sum().backward()
    g = raw.embedding.hnm_projection.weight.grad
    if g is None or float(g.abs().max()) == 0:
        fails.append("no gradient reaches the projection")
    opts.adamw.step()
    if float(raw.embedding.hnm_projection.weight.abs().max()) == 0:
        fails.append("projection did not move")
    print("new params:", sum(p.numel() for n_, p in raw.named_parameters() if n_.startswith("embedding.hnm_")))
    print(json.dumps({"ok": not fails, "fails": fails[:20]}, indent=1))
    sys.exit(1 if fails else 0)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("init"); i.add_argument("warm"); i.add_argument("out")
    i.add_argument("--k", type=int, default=65536); i.add_argument("--d", type=int, default=16)
    i.add_argument("--seed", type=int, default=0)
    c = sp.add_parser("check"); c.add_argument("workdir")
    c.add_argument("--k", type=int, default=65536); c.add_argument("--d", type=int, default=16)
    a = ap.parse_args()
    cmd_init(a) if a.cmd == "init" else cmd_check(a)


if __name__ == "__main__":
    main()
