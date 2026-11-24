#!/usr/bin/env python3
"""Slot 38: structural removal of layers, sub-layers and heads in the AttnRes-replace transformer (cmix-neif 2.0).

What "removing" means here (AttnRes replace mode, block 2; arch.py):
  * every sub-layer (mixer, MLP) reads a softmax mix over sources [x0, completed block summaries, running partial of
    the current block]; its output is added to the partial; the partial becomes a source when its block of 2 layers
    completes.
  * a removed sub-layer neither runs nor emits. Its depth query (q_mix / q_mlp) is unused. Nothing else changes: the
    other sub-layers' queries keep their weights; the softmax renormalises over the sources that exist. If the
    removed sub-layer would have been the first emitter of its block, the partial stays empty until the next
    emitter (so no zero source appears: a zero source would get logit w.rmsnorm(0) = 0 and take softmax weight).
    If a whole block pair is removed, that block contributes no summary at all.
  * this is exactly the network with those sub-layers deleted and the remaining layers kept in their AttnRes
    blocks (the engine would need a per-layer "present" list; slot 05 section 6).
  * a removed head: its slice of the output-projection input is zeroed (KDA: after the per-head gated RMSNorm, so
    the other heads are untouched; attention: one query head of the 3; the single KV head is shared and stays).
    Equivalent to deleting the head's q/k/v/gate rows and its output-projection columns.

Spec strings (joined by '+'):  L<l> whole layer | mix<l> mixer | mlp<l> MLP | P<p> AttnRes pair (layers 2p, 2p+1)
                               | H<l>.<h> head h of layer l | base (nothing removed)

    install(raw, cfg)          patch raw.compute_last_activation (once) and the output projections
    set_spec(raw, spec)        change what is removed (evaluation loop)
    freeze(raw, spec)          requires_grad False on removed parameters (training: DDP and both optimizers then
                               ignore them; their values stay as loaded)
"""
from __future__ import annotations

import os
import types

import torch

import arch
from pysrc.model import KimiLinearAttention, rms_norm, make_rope_args, make_flex_attention_block_mask, InitializeScales


def parse(spec: str, n_layers: int = 16):
    skip, heads = set(), {}
    for tok in [t for t in spec.split("+") if t and t != "base"]:
        if tok.startswith("mix"):
            skip.add((int(tok[3:]), "mix"))
        elif tok.startswith("mlp"):
            skip.add((int(tok[3:]), "mlp"))
        elif tok.startswith("L"):
            l = int(tok[1:])
            skip |= {(l, "mix"), (l, "mlp")}
        elif tok.startswith("P"):
            p = int(tok[1:])
            skip |= {(2 * p, "mix"), (2 * p, "mlp"), (2 * p + 1, "mix"), (2 * p + 1, "mlp")}
        elif tok.startswith("H"):
            l, h = tok[1:].split(".")
            heads.setdefault(int(l), set()).add(int(h))
        else:
            raise ValueError("bad spec token %r" % tok)
    for l, _ in skip:
        assert 0 <= l < n_layers, spec
    return skip, heads


def _head_mask(n_heads, d_head, drop, device):
    m = torch.ones(n_heads * d_head, dtype=torch.float32, device=device)
    for h in drop:
        m[h * d_head:(h + 1) * d_head] = 0
    return m


def set_spec(raw, spec: str):
    cfg = raw.cfg
    skip, heads = parse(spec, cfg.n_layers)
    dev = next(raw.parameters()).device
    masks = {}
    for l, hs in heads.items():
        att = raw.blocks[l].attention
        if isinstance(att, KimiLinearAttention):
            masks[l] = _head_mask(cfg.kimi_linear_n_heads, cfg.kimi_linear_d_head, hs, dev)
        else:
            masks[l] = _head_mask(cfg.n_query_heads, cfg.d_head, hs, dev)
    raw._s38 = {"spec": spec, "skip": frozenset(skip), "masks": masks}


def freeze(raw, spec: str):
    """parameters that no longer influence the output: removed sub-layers (+ their depth query, + the value-embedding
    table of a removed attention mixer that is its only user). Head removal keeps the tensors (masked; zero grads)."""
    skip, _ = parse(spec, raw.cfg.n_layers)
    n = 0
    for l, kind in sorted(skip):
        b = raw.blocks[l]
        mods = [b.attention, b.q_mix] if kind == "mix" else [b.mlp, b.q_mlp]
        for m in mods:
            for p in m.parameters():
                p.requires_grad_(False)
                n += p.numel()
        if kind == "mix" and raw.cfg.value_embedding_pattern is not None:
            ve = raw.cfg.value_embedding_pattern[l]
            if ve is not None and not any(raw.cfg.value_embedding_pattern[j] == ve and (j, "mix") not in skip
                                          for j in range(raw.cfg.n_layers)):
                for p in raw.value_embeddings[ve].parameters():
                    p.requires_grad_(False)
                    n += p.numel()
    return n


def live_params(raw):
    return sum(p.numel() for p in raw.parameters() if p.requires_grad)


def install(raw, cfg):
    """replace mode / block mode only (the shipped arch); keeps arch.depth_mix (so attnres_v10 swaps still apply)"""
    desc = getattr(raw, "_v7_arch", None)
    assert desc and desc["attnres"]["mode"] == "replace" and desc["attnres"]["block"] > 0, desc
    assert not arch.HUB and arch.IMPL != "stack", (arch.HUB, arch.IMPL)
    block_size = int(desc["attnres"]["block"])
    if not hasattr(raw, "_s38"):
        set_spec(raw, "base")

    for l, b in enumerate(raw.blocks):
        op = b.attention.output_projection
        if getattr(op, "_s38_patched", False):
            continue
        orig = op.forward

        def fwd(x, *a, _orig=orig, _l=l, **k):
            m = raw._s38["masks"].get(_l)
            if m is not None:
                x = x * m.to(x.dtype)
            return _orig(x, *a, **k)
        op.forward = fwd
        op._s38_patched = True

    def compute_last_activation(self, input_tokens, priors, cumulative_sequence_lengths, override_window_size=None,
                                initialize_scales=InitializeScales(None, None)):
        cfg_ = self.cfg
        skip = self._s38["skip"]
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
            # only the tables some live mixer reads (a frozen table's lookup is skipped entirely)
            need = {cfg_.value_embedding_pattern[l] for l in range(cfg_.n_layers)
                    if cfg_.value_embedding_pattern[l] is not None and (l, "mix") not in skip}
            ves = [e(input_tokens, initialize_scales=initialize_scales).view(hs) if i in need else None
                   for i, e in enumerate(self.value_embeddings)]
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
        for layer, block in enumerate(self.blocks):
            if layer % block_size == 0 and partial is not None:
                done_blocks.append(partial)
                partial = None
            if (layer, "mix") not in skip:
                h = arch.depth_mix(done_blocks + ([partial] if partial is not None else []), block.q_mix)
                if ckpt:
                    out = arch._tckpt.checkpoint(arch._attention_call, block, h, cu, rope_args, ve_by_layer[layer],
                                                 window_size, fbm, initialize_scales, use_reentrant=False)
                else:
                    out = arch._attention_call(block, h, cu, rope_args, ve_by_layer[layer], window_size, fbm,
                                               initialize_scales)
                partial = out if partial is None else partial + out
            if (layer, "mlp") not in skip:
                h = arch.depth_mix(done_blocks + ([partial] if partial is not None else []), block.q_mlp)
                if ckpt:
                    out = arch._tckpt.checkpoint(lambda hh, b=block: b.mlp(rms_norm(hh), initialize_scales=initialize_scales),
                                                 h, use_reentrant=False)
                else:
                    out = block.mlp(rms_norm(h), initialize_scales=initialize_scales)
                partial = out if partial is None else partial + out
        if partial is not None:
            done_blocks.append(partial)
        h = arch.depth_mix(done_blocks, self.blocks[-1].q_final)
        return rms_norm(h)

    raw.compute_last_activation = types.MethodType(compute_last_activation, raw)
    return raw
