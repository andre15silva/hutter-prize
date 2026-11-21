#!/usr/bin/env python3
"""Slot 25: looped depth for the cmix-neif 2.0 transformer (compute without bytes), function-preserving.

Extra passes ("ops") re-run an existing layer's mixer (KDA or windowed attention) and/or MLP with the SAME weights at a
chosen depth. Each op owns one AttnRes depth query (192 floats, initialised as a copy of its source sub-layer's query)
and one scalar gate g (initialised to 0). Its output, times LOOP25_GSCALE * g, is added to the running partial sum of
the AttnRes block it sits in. With g = 0 the partial sum is unchanged bit for bit and nothing reads the op's output, so
the network computes exactly the function of its parent; after the first optimizer step g != 0 and the shared weights
receive gradients from both passes. Shipped bytes: 193 numbers per op (no new matrix).

Spec (env LOOP25_OPS or --ops): ';'-separated  AFTER:KIND:SRC   AFTER = original layer the op follows (0..15),
KIND = mix | mlp | layer (= mix then mlp), SRC = layer whose modules are re-used.
  "9:layer:8;9:layer:9"  = a second pass of AttnRes block (8, 9), right after layer 9.
Parameters: blocks.<AFTER>.loop<j>_q.w (192) and blocks.<AFTER>.loop<j>_g (1), j = op index in spec order; both are
1-D parameters inside model.blocks, so pysrc.optimizer.make_optimizers puts them into AdamW.

Use: import loop25; loop25.patch() BEFORE rx3/rx3a/rx7q build their model (wraps arch.install; supported arch:
AttnRes replace, block mode, no hub, impl fused|naive - the shipped chain's configuration).

CLI:
  loop25.py init  <parent.tch> <out.tch> --ops SPEC [--qinit src|zero]   # parent + loop params (gates 0)
  loop25.py check --ops SPEC [--init out.tch]                            # CPU: plumbing test vs upstream arch.py
  loop25.py cost  --ops SPEC                                             # engine hours of the extra passes
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import types

import torch
from torch import nn
import torch.utils.checkpoint as _tckpt

D_MODEL = 192
N_LAYERS = 16
KIMI = [True, True, True, False] * 4          # shipped layer pattern (layers 3, 7, 11, 15 are windowed attention)

# engine hours per extra pass (slot 02 profile, 49.18 h basis; docs/notes/25-looped-depth.md section 1):
# int4 matmuls 15.3 h, windowed attention 5.9 h (4 layers), KDA recurrence 3.4 h (12 layers), glue 1.9 h.
# MLP = 62 % of matmul time (slot 05): 9.5 h / 16 = 0.59 h per MLP; mixer matmuls 5.8 h / 16 = 0.36 h;
# KDA recurrence 0.28 h; attention 1.48 h; glue (norms, AttnRes reads, quant) 0.06 h per sub-layer.
H_MLP, H_MIXMM, H_KDA, H_ATT, H_GLUE = 0.59, 0.36, 0.28, 1.48, 0.06


def parse(spec: str) -> list[dict]:
    ops = []
    for part in [p.strip() for p in (spec or "").split(";") if p.strip()]:
        f = part.split(":")
        after, kind, src = int(f[0]), f[1], int(f[2])
        assert 0 <= after < N_LAYERS and 0 <= src < N_LAYERS and kind in ("mix", "mlp", "layer"), part
        for k in (["mix", "mlp"] if kind == "layer" else [kind]):
            ops.append({"after": after, "kind": k, "src": src})
    return ops


def op_hours(op: dict) -> float:
    if op["kind"] == "mlp":
        return H_MLP + H_GLUE
    return H_MIXMM + (H_KDA if KIMI[op["src"]] else H_ATT) + H_GLUE


def keys(ops):
    return [("blocks.%d.loop%d_q.w" % (o["after"], j), "blocks.%d.loop%d_g" % (o["after"], j)) for j, o in enumerate(ops)]


# ------------------------------------------------------------------------------------------------ model patch
def install_loops(raw, cfg, ops: list[dict], gscale: float, main: bool = True, ckpt_extra: bool = False) -> dict:
    import arch
    from pysrc.model import rms_norm, make_rope_args, make_flex_attention_block_mask, InitializeScales

    desc = getattr(raw, "_v7_arch", None) or {}
    a = desc.get("attnres") or {}
    assert a.get("mode") == "replace" and int(a.get("block", 0)) > 0, "loop25: needs AttnRes replace, block mode"
    assert not arch.HUB and arch.IMPL in ("fused", "naive"), "loop25: hub/stack implementations not supported"
    block_size = int(a["block"])
    dev = next(raw.parameters()).device
    for j, op in enumerate(ops):
        b = raw.blocks[op["after"]]
        if not hasattr(b, "loop%d_q" % j):     # a re-install (tests) keeps the existing parameters
            setattr(b, "loop%d_q" % j, arch.DepthQuery(cfg.d_model, False).to(dev))
            b.register_parameter("loop%d_g" % j, nn.Parameter(torch.zeros(1, dtype=torch.float32, device=dev)))
    by_after = {}
    for j, op in enumerate(ops):
        by_after.setdefault(op["after"], []).append((j, op))

    def compute_last_activation(self, input_tokens, priors, cumulative_sequence_lengths, override_window_size=None,
                                initialize_scales=InitializeScales(None, None)):
        # = arch.install's replace/block path (non-gated, no hub, no stack), plus the extra ops after their layer
        cfg_ = self.cfg
        batch_size, sequence_length = input_tokens.shape
        window_size = override_window_size if override_window_size is not None else cfg_.window_size
        fbm = (make_flex_attention_block_mask(cumulative_sequence_lengths=cumulative_sequence_lengths,
                                              sequence_length=sequence_length, window_size=window_size,
                                              device=input_tokens.device)
               if cfg_.attention_implementation == "flex_attention" else None)
        if priors is not None:
            priors = priors.to(cfg_.activation_dtype)
        tok = self.embedding(input_tokens, initialize_scales=initialize_scales)
        if cfg_.embedding_norm:
            tok = rms_norm(tok)
        x = tok
        if cfg_.prior_embedding:
            pe = self.prior_embedding(self.prior_embedding_input(priors), initialize_scales=initialize_scales)
            if cfg_.prior_embedding_norm:
                pe = rms_norm(pe)
            x = x + pe
        if cfg_.value_embedding_pattern is not None:
            hs = (batch_size, sequence_length, cfg_.n_key_value_heads, cfg_.d_head)
            ves = [e(input_tokens, initialize_scales=initialize_scales).view(hs) for e in self.value_embeddings]
            ve_by_layer = [ves[cfg_.value_embedding_pattern[l]] if cfg_.value_embedding_pattern[l] is not None else None
                           for l in range(cfg_.n_layers)]
        else:
            ve_by_layer = [None] * cfg_.n_layers
        rope_args = make_rope_args(sequence_length=sequence_length, cfg=cfg_, device=x.device)
        cu = cumulative_sequence_lengths
        ckpt = (bool(cfg_.gradient_checkpointing) and self.training and torch.is_grad_enabled()
                and os.environ.get("TF2_AR_CKPT", "1") == "1")
        done_blocks = [x]
        partial = None

        def read(q):
            cur = [partial] if partial is not None else []
            return arch.depth_mix(done_blocks + cur, q)

        def run_mix(src, h):
            blk = self.blocks[src]
            if ckpt:
                return _tckpt.checkpoint(arch._attention_call, blk, h, cu, rope_args, ve_by_layer[src], window_size,
                                         fbm, initialize_scales, use_reentrant=False)
            return arch._attention_call(blk, h, cu, rope_args, ve_by_layer[src], window_size, fbm, initialize_scales)

        def run_mlp(src, h):
            blk = self.blocks[src]
            if ckpt:
                return _tckpt.checkpoint(lambda hh, b=blk: b.mlp(rms_norm(hh), initialize_scales=initialize_scales),
                                         h, use_reentrant=False)
            return blk.mlp(rms_norm(h), initialize_scales=initialize_scales)

        for layer, block in enumerate(self.blocks):
            if layer % block_size == 0 and partial is not None:
                done_blocks.append(partial)
                partial = None
            out = run_mix(layer, read(block.q_mix))
            partial = out if partial is None else partial + out
            out = run_mlp(layer, read(block.q_mlp))
            partial = partial + out
            for j, op in by_after.get(layer, ()):
                q = getattr(block, "loop%d_q" % j)
                g = getattr(block, "loop%d_g" % j)
                if ckpt_extra and self.training and torch.is_grad_enabled() and not ckpt:
                    # activation checkpointing of the extra pass only (memory: the control fills 36 of 40 GB);
                    # recomputed in backward, values unchanged
                    srcs = done_blocks + [partial]

                    def extra(*s, q=q, op=op):
                        hh = arch.depth_mix(list(s), q)
                        return run_mix(op["src"], hh) if op["kind"] == "mix" else run_mlp(op["src"], hh)
                    out = _tckpt.checkpoint(extra, *srcs, use_reentrant=False)
                else:
                    h = read(q)
                    out = run_mix(op["src"], h) if op["kind"] == "mix" else run_mlp(op["src"], h)
                partial = partial + out * (gscale * g).to(out.dtype)
        h = arch.depth_mix(done_blocks + [partial], self.blocks[-1].q_final)
        return rms_norm(h)

    raw.compute_last_activation = types.MethodType(compute_last_activation, raw)
    d = {"loop25": {"ops": ops, "gscale": gscale, "ckpt_extra": ckpt_extra, "new_params": len(ops) * (cfg.d_model + 1),
                    "engine_hours": round(sum(op_hours(o) for o in ops), 3)}}
    raw._loop25 = d
    if main:
        print("loop25:", json.dumps(d), flush=True)
    return d


_PATCHED = False


def patch(spec: str | None = None, gscale: float | None = None, ckpt_extra: bool | None = None):
    """wrap arch.install so every model built after this call (rx3, rx3a, rx7q, qeval ...) gets the loops"""
    global _PATCHED
    if _PATCHED:
        return
    import arch
    spec = os.environ.get("LOOP25_OPS", "") if spec is None else spec
    gscale = float(os.environ.get("LOOP25_GSCALE", "10")) if gscale is None else gscale
    ckpt_extra = os.environ.get("LOOP25_CKPT", "0") == "1" if ckpt_extra is None else ckpt_extra
    ops = parse(spec)
    if not ops:
        return
    orig = arch.install

    def install(raw, cfg, arch_cfg, main=True):
        d = orig(raw, cfg, arch_cfg, main)
        if getattr(raw, "_loop25", None) is None and len(getattr(raw, "blocks", [])) == N_LAYERS:
            install_loops(raw, cfg, ops, gscale, main, ckpt_extra)
        return d

    arch.install = install
    try:   # more AttnRes read positions -> more dynamo specialisations of the arch frame
        torch._dynamo.config.recompile_limit = max(int(torch._dynamo.config.recompile_limit), 128)
    except Exception:  # noqa: BLE001
        pass
    _PATCHED = True


# ------------------------------------------------------------------------------------------------ CLI
def cmd_init(a):
    ops = parse(a.ops)
    sd = torch.load(a.parent, map_location="cpu", weights_only=True)
    for (kq, kg), op in zip(keys(ops), ops):
        assert kq not in sd and kg not in sd, kq
        src = "blocks.%d.%s.w" % (op["src"], "q_mix" if op["kind"] == "mix" else "q_mlp")
        sd[kq] = sd[src].clone() if a.qinit == "src" else torch.zeros_like(sd[src])
        sd[kg] = torch.zeros(1, dtype=torch.float32)
    torch.save(sd, a.out)
    meta = {"parent": os.path.abspath(a.parent), "ops": ops, "spec": a.ops, "qinit": a.qinit,
            "engine_hours": round(sum(op_hours(o) for o in ops), 3), "new_keys": [k for kk in keys(ops) for k in kk]}
    json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(meta))


def cmd_cost(a):
    ops = parse(a.ops)
    for o in ops:
        print("%-4s src %2d (%s) after %2d: %.2f h" % (o["kind"], o["src"], "KDA" if KIMI[o["src"]] else "ATT",
                                                     o["after"], op_hours(o)))
    print("total extra engine hours: %.2f (shipped transformer 26.5 h); new numbers %d"
          % (sum(op_hours(o) for o in ops), len(ops) * 193))


def cmd_check(a):
    """CPU plumbing test (no GPU kernels): the mixer call is replaced by a deterministic CPU stand-in that uses the
    block's own query projection (KDA) or q projection (attention); MLPs, embeddings, AttnRes reads are the real code.
    Asserts: (1) loops with g = 0 give a result bit-identical to upstream arch.py's replace path, (2) g != 0 changes
    it, (3) a parent state + loop init loads strictly, (4) make_optimizers covers every parameter, the loop params in
    AdamW, (5) gradients reach the shared weights through the extra pass once g != 0."""
    sys.path.insert(0, os.getcwd())
    import rx3
    import arch
    from pysrc.optimizer import make_optimizers, OptimizerConfig, MuonConfig, AdamWConfig
    torch.manual_seed(0)
    cfgj = json.load(open(a.cfg)) if a.cfg else {}
    if not cfgj:
        cfgj = json.load(open(os.path.join(os.environ["HP_T3"], "chain", "01_b1_bf16.json")))
    cfgj = dict(cfgj)
    cfgj.setdefault("arch", {"attnres": {"mode": "replace", "block": 2, "impl": "fused"}})
    cfgj["arch"] = {"attnres": dict(cfgj["arch"]["attnres"], impl="naive")}   # naive depth mix runs on CPU
    ops = parse(a.ops)
    dev = torch.device("cpu")

    # model A: upstream arch only; model B: same weights + loops
    raw_a, cfg = rx3.build_model(cfgj, "bf16", dev, False)
    arch.install(raw_a, cfg, cfgj["arch"], False)
    patch(a.ops, a.gscale)
    raw_b, _ = rx3.build_model(cfgj, "bf16", dev, False)
    arch.install(raw_b, cfg, cfgj["arch"], False)
    assert getattr(raw_b, "_loop25", None) is not None, "loops not installed"
    attn_names = {n for n, _ in raw_a.blocks[3].attention.named_children()}
    qn = [n for n in attn_names if n.startswith("q")]
    print("windowed-attention children:", sorted(attn_names))

    def stub(block, h, cu, rope_args, value_embedding, window_size, fbm, init):
        from pysrc.model import rms_norm
        att = block.attention
        name = "query_projection" if hasattr(att, "query_projection") else sorted(qn)[0]
        return torch.tanh(getattr(att, name)(rms_norm(h), initialize_scales=init))[..., :D_MODEL]

    arch._attention_call = stub
    init_path = a.init
    sd_a = raw_a.state_dict()
    if init_path:
        sd = torch.load(init_path, map_location="cpu", weights_only=True)
        res = raw_b.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".qrow")}, strict=True)
        raw_a.load_state_dict({k: v for k, v in sd.items() if "loop" not in k}, strict=True)
        print("strict load of", init_path, "OK", res)
    else:
        sdb = dict(sd_a)
        for (kq, kg), op in zip(keys(ops), ops):
            sdb[kq] = sd_a["blocks.%d.%s.w" % (op["src"], "q_mix" if op["kind"] == "mix" else "q_mlp")].clone()
            sdb[kg] = torch.zeros(1)
        raw_b.load_state_dict(sdb, strict=True)
    # non-trivial depth queries so that the reads are not uniform
    with torch.no_grad():
        for m in (raw_a, raw_b):
            g = torch.Generator().manual_seed(7)
            for n, p in m.named_parameters():
                if n.endswith((".q_mix.w", ".q_mlp.w", ".q_final.w")):
                    p.copy_(torch.randn(p.shape, generator=g) * 0.3)
        for (kq, kg), op in zip(keys(ops), ops):
            src = "blocks.%d.%s.w" % (op["src"], "q_mix" if op["kind"] == "mix" else "q_mlp")
            dict(raw_b.named_parameters())[kq].copy_(dict(raw_b.named_parameters())[src])
    T = 96
    tokens = torch.randint(0, 208, (1, T), dtype=torch.int64)
    priors = torch.log_softmax(torch.randn(1, T, 208), -1)
    cu = torch.tensor([[0, 40, T]], dtype=torch.int32)
    raw_a.eval(); raw_b.eval()
    with torch.no_grad():
        ya = raw_a.compute_last_activation(tokens, priors, cu)
        yb = raw_b.compute_last_activation(tokens, priors, cu)
    exact = bool(torch.equal(ya, yb))
    print("g=0: bit-identical to upstream arch.py:", exact, "max|diff|", float((ya - yb).abs().max()))
    assert exact
    with torch.no_grad():
        for _, kg in keys(ops):
            dict(raw_b.named_parameters())[kg].fill_(0.05)
        yc = raw_b.compute_last_activation(tokens, priors, cu)
    print("g=0.05: max|diff| %.4g (must be > 0)" % float((ya - yc).abs().max()))
    assert float((ya - yc).abs().max()) > 0
    # gradient through the extra pass reaches the shared weights
    raw_b.train()
    for p in raw_b.parameters():
        p.grad = None
    raw_b.compute_last_activation(tokens, priors, cu).float().square().mean().backward()
    for j, op in enumerate(ops):
        kg = keys(ops)[j][1]
        gg = dict(raw_b.named_parameters())[kg].grad
        assert gg is not None and float(gg.abs()) > 0, ("no gate gradient", kg)
    src_w = raw_b.blocks[ops[0]["src"]].mlp.up.weight if ops[0]["kind"] == "mlp" else None
    if src_w is not None:
        assert src_w.grad is not None and float(src_w.grad.abs().sum()) > 0
    # the checkpointed extra pass gives the same output and the same gradients
    grads1 = {n: p.grad.clone() for n, p in raw_b.named_parameters() if p.grad is not None}
    install_loops(raw_b, cfg, ops, a.gscale, False, ckpt_extra=True)
    for p in raw_b.parameters():
        p.grad = None
    y2 = raw_b.compute_last_activation(tokens, priors, cu)
    y2.float().square().mean().backward()
    grads2 = {n: p.grad for n, p in raw_b.named_parameters() if p.grad is not None}
    assert grads1.keys() == grads2.keys()
    gmax = max(float((grads1[n] - grads2[n]).abs().max()) for n in grads1)
    print("checkpointed extra passes: max |grad diff| %.3g over %d tensors" % (gmax, len(grads1)))
    assert gmax == 0.0
    opts = make_optimizers(raw_b, OptimizerConfig(
        learning_rate_multiplier_schedule=lambda f: 1.0,
        second_order_config=MuonConfig(base_learning_rate=5e-4, weight_decay=0.1, momentum=0.95,
                                       adjust_lr_fn="match_rms_adamw"),
        adamw_config=AdamWConfig(base_learning_rate=5e-4, weight_decay=0.01, betas=(0.95, 0.99))))
    adam_ids = {id(p) for g in opts.adamw.param_groups for p in g["params"]}
    loop_params = [p for n, p in raw_b.named_parameters() if ".loop" in n]
    assert len(loop_params) == 2 * len(ops) and all(id(p) in adam_ids for p in loop_params)
    na = sum(p.numel() for p in raw_a.parameters())
    nb = sum(p.numel() for p in raw_b.parameters())
    print("params: upstream %d, looped %d (+%d = %d ops x 193)" % (na, nb, nb - na, len(ops)))
    assert nb - na == 193 * len(ops)
    print(json.dumps(raw_b._loop25))
    print("LOOP25 CHECK PASSED")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("parent"); p.add_argument("out"); p.add_argument("--ops", required=True)
    p.add_argument("--qinit", default="src", choices=["src", "zero"])
    p = sub.add_parser("check"); p.add_argument("--ops", required=True); p.add_argument("--init", default="")
    p.add_argument("--cfg", default=""); p.add_argument("--gscale", type=float, default=10.0)
    p = sub.add_parser("cost"); p.add_argument("--ops", required=True)
    a = ap.parse_args()
    {"init": cmd_init, "check": cmd_check, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    main()
