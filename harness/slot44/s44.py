#!/usr/bin/env python3
"""Slot 44: ladder arms for literature-review ideas 5, 6, 9 and 10 on top of upstream's rx7q.py.

Installed by rx7q_s44.py from cfg["_slot44"] = {"spec": "<feat>[,<feat>...]", ...}. Features:

  sel        selective attention (Leviathan et al., arXiv 2410.02703) in the softmax-attention layers. Head 0's
             logits, ReLU'd, are summed over earlier queries; every head's logit to key k at query i is lowered by
             sigma_l * F[i, k], F[i, k] = sum_{k < i' < i} relu(s0[i', k]) (no self-masking, the first token of a
             document is never masked, as Leviathan's BOS). sigma_l: one scalar per layer, initialised to 0
             (function-preserving at insertion). Implementations (cfg _slot44.sel_impl): "flex" (F materialised in
             query blocks, subtracted inside flex_attention by a score_mod) or "dense" (blocked dense attention).
  vmix       a separate AttnRes depth read for the value stream of every mixer (MUDDFormer's multiway V
             aggregator): v projections read rms_norm(mix(q_v)); q_v initialised to a copy of q_mix (exact).
  vres       value residual (ResFormer): softmax layers v += lam_l * v(first softmax layer); KDA layers
             v += lam_l * v(layer 0) (post short-conv values). lam_l: one scalar per layer, init 0 (exact).
  tieK       tie only the KDA projections and gates (q/k/v/o, forget-gate and output-gate up/down) of layers
             l <-> l+8 (6 KDA pairs); MLPs, convs, beta, softmax attention stay per layer. Needs a tied init.
  adm        AdEMAMix slow momentum (Pagliardini et al. 2409.03137) on Muon and AdamW: a slow EMA m2 (beta3) is
             added as alpha * m2 to the Nesterov update before orthogonalisation (Muon) / to the bias-corrected
             first moment (AdamW). alpha and beta3 warm up over warm_steps (paper's schedulers).
             Keys: adm_alpha, adm_beta3, adm_warm (steps).
  wd         Muon weight decay override: key muon_wd.

Everything else is rx7q unchanged; an empty spec is the plain control.
"""
from __future__ import annotations

import dataclasses
import math
import os
import sys

import torch
import torch.nn.functional as Fn
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))

ATTN_LAYERS = (3, 7, 11, 15)


# ============================================================================ selective attention: the math
@torch._dynamo.disable
def doc_ids_of(cu: torch.Tensor, T: int) -> torch.Tensor:
    """document index per position (int64, [T]) from cumulative_sequence_lengths [1, n+1] (eager: inductor cannot
    lower bucketize on a sliced boundary tensor, 'NotImplementedError: SliceView')"""
    pos = torch.arange(T, device=cu.device, dtype=torch.int64)
    b = cu.reshape(-1).to(torch.int64)
    return torch.bucketize(pos, b[1:-1], right=True) if b.numel() > 2 else torch.zeros_like(pos)


def _key_blocks(x: torch.Tensor, C: int, Wp: int, nb: int, fill=0, fill_back=None):
    """x [T, ...] -> [nb, Wp + C, ...]: block b holds positions b*C - Wp ... b*C + C - 1 (front/back padded)"""
    T = x.shape[0]
    Tp = nb * C
    fb = fill if fill_back is None else fill_back
    xp = torch.cat([x.new_full((Wp,) + tuple(x.shape[1:]), fill), x,
                    x.new_full((Tp - T,) + tuple(x.shape[1:]), fb)], 0)
    u = xp.unfold(0, Wp + C, C)                       # [nb, ..., Wp + C]
    return u.movedim(-1, 1)                           # [nb, Wp + C, ...]


def _q_blocks(x: torch.Tensor, C: int, nb: int, fill=0):
    T = x.shape[0]
    Tp = nb * C
    xp = torch.cat([x, x.new_full((Tp - T,) + tuple(x.shape[1:]), fill)], 0)
    return xp.view((nb, C) + tuple(x.shape[1:]))


def _cd(x):
    """compute dtype: float64 stays float64 (tests), everything else fp32"""
    return torch.float64 if x.dtype == torch.float64 else torch.float32


def _geometry(T, W, C):
    Wp = ((W + C - 1) // C) * C
    nb = (T + C - 1) // C
    return Wp, nb


def _masks(doc: torch.Tensor, W: int, C: int, Wp: int, nb: int):
    """valid [nb, C, Wp+C] (causal, window, same document), selectable [nb, C, Wp+C] (valid, not self, key not a
    document start)"""
    dq = _q_blocks(doc, C, nb, fill=-2)                                                 # [nb, C]
    dk = _key_blocks(doc, C, Wp, nb, fill=-1, fill_back=-2)                             # [nb, Wp+C]
    start = torch.ones_like(doc, dtype=torch.bool)
    start[1:] = doc[1:] != doc[:-1]
    sk = _key_blocks(start, C, Wp, nb, fill=True)                                                        # [nb, Wp+C]
    r = torch.arange(C, device=doc.device).view(C, 1)
    j = torch.arange(Wp + C, device=doc.device).view(1, Wp + C)
    dist = r + Wp - j                                                                                    # q - k
    cw = (dist >= 0) & (dist < W)                                                                        # [C, Wp+C]
    valid = cw.unsqueeze(0) & (dq.unsqueeze(-1) == dk.unsqueeze(1))
    selectable = valid & (dist != 0).unsqueeze(0) & ~sk.unsqueeze(1)
    return valid, selectable


def selection_F(q0: torch.Tensor, k0: torch.Tensor, doc: torch.Tensor, W: int, C: int, scale: float):
    """F [nb, C, Wp+C] (fp32): F[b, r, j] = sum over earlier queries i' < i of relu(s0[i', k]) for i = b*C + r and
    k = b*C - Wp + j, restricted to valid, selectable pairs. q0 [T, D], k0 [T, D] (head 0 / its KV head)."""
    T, D = q0.shape
    Wp, nb = _geometry(T, W, C)
    valid, selectable = _masks(doc, W, C, Wp, nb)
    qb = _q_blocks(q0.to(_cd(q0)), C, nb)                              # [nb, C, D]
    kb = _key_blocks(k0.to(_cd(q0)), C, Wp, nb)                        # [nb, Wp+C, D]
    s0 = torch.bmm(qb, kb.transpose(1, 2)) * scale                     # [nb, C, Wp+C]
    S = torch.where(selectable, s0.relu(), 0.0)
    Fin = torch.cumsum(S, 1) - S                                       # earlier queries of the same block
    col = S.sum(1)                                                     # [nb, Wp+C]: this block's column sums
    nkb = Wp // C + 1
    colb = col.view(nb, nkb, C)
    P = torch.zeros_like(colb)
    for s in range(1, nkb):                                            # earlier blocks b - s see key block jb + s
        if s >= nb:
            break
        P = P + Fn.pad(colb[:-s, s:], (0, 0, 0, s, s, 0))
    return Fin + P.view(nb, 1, Wp + C)


def dense_selective_attention(q, k, v, doc, W, C, scale, sigma, sel_head=0):
    """reference / fallback: blocked dense attention with the selection term. q [T, H, D], k, v [T, Hkv, D]
    (Hkv = 1 or H). Returns [T, H, D] in q's dtype."""
    T, H, D = q.shape
    Wp, nb = _geometry(T, W, C)
    valid, _ = _masks(doc, W, C, Wp, nb)
    cd = _cd(q)
    Fs = selection_F(q[:, sel_head], k[:, 0 if k.shape[1] == 1 else sel_head], doc, W, C, scale) * sigma.to(cd)
    qb = _q_blocks(q.to(cd), C, nb)                                    # [nb, C, H, D]
    kb = _key_blocks(k.to(cd), C, Wp, nb)                              # [nb, Wp+C, Hkv, D]
    vb = _key_blocks(v.to(cd), C, Wp, nb)
    if kb.shape[2] == 1:
        kb = kb.expand(-1, -1, H, -1)
        vb = vb.expand(-1, -1, H, -1)
    lg = torch.einsum("brhd,bjhd->bhrj", qb, kb) * scale - Fs.unsqueeze(1)
    lg = lg.masked_fill(~valid.unsqueeze(1), float("-inf"))
    p = lg.softmax(-1)
    o = torch.einsum("bhrj,bjhd->brhd", p, vb).reshape(nb * C, H, D)[:T]
    return o.to(q.dtype)


def naive_selective_attention(q, k, v, doc, W, scale, sigma, sel_head=0):
    """O(T^2) reference straight from Leviathan's pseudocode (for tests): S = relu(head-0 logits), masked, no self,
    no document-start key; F = exclusive cumsum over queries; logits -= sigma * F."""
    T, H, D = q.shape
    qf, kf, vf = q.double(), k.double(), v.double()
    if kf.shape[1] == 1:
        kf = kf.expand(-1, H, -1)
        vf = vf.expand(-1, H, -1)
    lg = torch.einsum("ihd,jhd->hij", qf, kf) * scale
    i = torch.arange(T).view(T, 1)
    j = torch.arange(T).view(1, T)
    valid = (j <= i) & (i - j < W) & (doc.view(T, 1) == doc.view(1, T))
    start = torch.ones(T, dtype=torch.bool)
    start[1:] = doc[1:] != doc[:-1]
    S = torch.where(valid & (i != j) & ~start.view(1, T), lg[sel_head].relu(), 0.0)
    Fm = torch.cumsum(S, 0) - S
    lg = lg - float(sigma) * Fm.unsqueeze(0)
    lg = lg.masked_fill(~valid.unsqueeze(0), float("-inf"))
    return torch.einsum("hij,jhd->ihd", lg.softmax(-1), vf).to(q.dtype)


def _sel_F_ckpt(q0, k0, doc, W, C, scale, sigma):
    """sigma * F through activation checkpointing (only q0, k0 are kept for backward)"""
    import torch.utils.checkpoint as ck

    def f(q0_, k0_, sg_):
        return selection_F(q0_, k0_, doc, W, C, scale) * sg_.to(_cd(q0_))
    if torch.is_grad_enabled() and (q0.requires_grad or sigma.requires_grad):
        return ck.checkpoint(f, q0, k0, sigma, use_reentrant=False)
    return f(q0, k0, sigma)


@torch._dynamo.disable
def _sel_F_eager(q, k, doc, W, C, scale, sigma):
    """eager (graph break): head 0 of q [1, T, H, D] and KV head 0 of k [1, T, Hkv, D] -> sigma * F, flattened to
    [nb * C, Wp + C] and contiguous (the flex template reads it as a captured buffer)"""
    Fs = _sel_F_ckpt(q[0, :, 0], k[0, :, 0], doc, W, C, scale, sigma)
    return Fs.reshape(-1, Fs.shape[-1]).contiguous()


def _dense_ckpt(q, k, v, doc, W, C, scale, sigma, G):
    """dense selective attention in groups of query blocks, each group checkpointed (bounded memory)"""
    import torch.utils.checkpoint as ck
    T = q.shape[0]
    Wp, nb = _geometry(T, W, C)
    Fs = _sel_F_ckpt(q[:, 0], k[:, 0], doc, W, C, scale, sigma)        # [nb, C, Wp+C], sigma folded in
    valid, _ = _masks(doc, W, C, Wp, nb)
    H = q.shape[1]
    qb = _q_blocks(q, C, nb)
    kb = _key_blocks(k, C, Wp, nb)
    vb = _key_blocks(v, C, Wp, nb)

    def grp(qg, kg, vg, Fg, mg):
        if kg.shape[2] == 1:
            kg = kg.expand(-1, -1, H, -1)
            vg = vg.expand(-1, -1, H, -1)
        cd = _cd(qg)
        lg = torch.einsum("brhd,bjhd->bhrj", qg.to(cd), kg.to(cd)) * scale - Fg.unsqueeze(1)
        lg = lg.masked_fill(~mg.unsqueeze(1), float("-inf"))
        return torch.einsum("bhrj,bjhd->brhd", lg.softmax(-1), vg.to(cd)).to(q.dtype)
    outs = []
    for g0 in range(0, nb, G):
        sl = slice(g0, min(nb, g0 + G))
        if torch.is_grad_enabled():
            outs.append(ck.checkpoint(grp, qb[sl], kb[sl], vb[sl], Fs[sl], valid[sl], use_reentrant=False))
        else:
            outs.append(grp(qb[sl], kb[sl], vb[sl], Fs[sl], valid[sl]))
    return torch.cat(outs, 0).reshape(nb * C, H, -1)[:T]


@torch._dynamo.disable
def _dense_eager(q, k, v, doc, W, C, scale, sigma, G):
    """eager (graph break); q, k, v in the model layout [1, T, H(kv), D] -> [1, T, H, D]"""
    return _dense_ckpt(q[0], k[0], v[0], doc, W, C, scale, sigma, G).unsqueeze(0)

SEL = {"impl": "flex", "C": 256, "G": 16}


def flex_selective(q, k, v, doc, W, scale, sigma, block_mask):
    """q [B=1, T, H, D] etc. (model layout). F computed eagerly (graph break) with checkpointing; the attention
    itself is upstream's flex_attention call with a score_mod subtracting sigma * F."""
    from torch.nn.attention.flex_attention import flex_attention
    C = SEL["C"]
    T = q.shape[1]
    Wp, nb = _geometry(T, W, C)
    F2 = _sel_F_eager(q, k, doc, W, C, scale, sigma)                  # [nb*C, Wp+C] fp32, sigma folded in
    WC = Wp + C

    def score_mod(score, b, h, qi, ki):
        j = ki - (qi // C) * C + Wp
        j = torch.clamp(j, 0, WC - 1)
        return score - F2[qi, j]

    D = q.shape[-1]
    if D < 16:   # inductor's flex template needs a head dim >= 16 (rungs: 10 / 14 / 20): zero padding changes nothing
        pad = (0, 16 - D)
        q, k, v = Fn.pad(q, pad), Fn.pad(k, pad), Fn.pad(v, pad)
    o = flex_attention(query=q.transpose(-2, -3), key=k.transpose(-2, -3), value=v.transpose(-2, -3),
                       score_mod=score_mod, block_mask=block_mask, scale=scale,
                       enable_gqa=q.size(-2) != k.size(-2)).transpose(-2, -3)
    return o[..., :D].contiguous()


# ============================================================================ mixer forwards (copies + changes)
def attn_forward(att, x, xv, cu, rope_args, value_embedding, window_size, fbm, init, layer, ctx):
    """pysrc.model.Attention.forward (d_mla None, no qkv quantization, flex) with: value input xv (vmix),
    value residual (vres), selective attention (sel). Returns y."""
    import pysrc.model as pm
    from pysrc.attention_function import AttentionFunctionArguments, attention_function
    cfg = att.cfg
    assert cfg.d_mla is None and cfg.qkv_quantization is None and cfg.dropout == 0
    B, T, _ = x.shape
    q = att.query_projection(x, initialize_scales=init).view(B, T, cfg.n_query_heads, cfg.d_head)
    k = att.key_projection(x, initialize_scales=init).view(B, T, cfg.n_key_value_heads, cfg.d_head)
    v = att.value_projection(xv, initialize_scales=init).view(B, T, cfg.n_key_value_heads, cfg.d_head)
    if cfg.value_embedding_pattern is not None:
        coef = att.value_embedding_coefficients()
        v = coef[0] * v + coef[1] * value_embedding if value_embedding is not None else coef[0] * v
    if getattr(att, "_s44_vres_src", False):
        ctx["v_attn"] = v
    lam = getattr(att, "s44_vres", None)
    if lam is not None:
        v = v + lam.to(v.dtype) * ctx["v_attn"]
    if cfg.query_key_norm:
        q = pm.rms_norm(q)
        k = pm.rms_norm(k)
        if cfg.query_key_norm_gain:
            q = q * att.query_norm_gain().view(cfg.n_query_heads, cfg.d_head)
            k = k * att.key_norm_gain().view(cfg.n_key_value_heads, cfg.d_head)
    if cfg.rope_base is not None:
        q = pm.rope(q, rope_args)
        k = pm.rope(k, rope_args)
    mult = (cfg.window_size_multipliers[cfg.attention_weight_sharing_pattern[layer]]
            if cfg.window_size_multipliers is not None else 1)
    ws = window_size * mult if window_size is not None else None
    sigma = getattr(att, "s44_sigma", None)
    qa, ka, va = q.to(cfg.attention_dtype), k.to(cfg.attention_dtype), v.to(cfg.attention_dtype)
    if sigma is None:
        y = attention_function(AttentionFunctionArguments(
            implementation=cfg.attention_implementation, queries=qa, keys=ka, values=va,
            cumulative_sequence_lengths=cu, max_variable_sequence_length=cfg.max_variable_sequence_length,
            window_size=ws, scale=cfg.attention_scale, dropout=0.0, flex_attention_block_mask=fbm))
    else:
        assert B == 1 and cu is not None and ws is not None and isinstance(ws, int)
        scale = cfg.attention_scale if cfg.attention_scale is not None else cfg.d_head ** -0.5
        if ctx.get("doc") is None:
            ctx["doc"] = doc_ids_of(cu, T)
        if SEL["impl"] == "flex":
            y = flex_selective(qa, ka, va, ctx["doc"], ws, scale, sigma, fbm)
        else:
            y = _dense_eager(qa, ka, va, ctx["doc"], ws, SEL["C"], scale, sigma, SEL["G"])
    y = y.to(cfg.activation_dtype)
    return att.output_projection(y.contiguous().view(B, T, cfg.n_query_heads * cfg.d_head), initialize_scales=init)


def kda_forward(att, x, xv, cu, init, ctx):
    """pysrc.model.KimiLinearAttention.forward with value input xv (vmix) and value residual (vres). fla calls go
    through pysrc.model's module globals (speedpatch's wrappers)."""
    import pysrc.model as pm
    cfg = att.cfg
    B, T, _ = x.shape
    cu_s = None
    if cu is not None:
        assert cu.ndim == 2 and cu.size(0) == 1 and B == 1
        cu_s = cu.squeeze(0)
    queries = att.query_convolution(att.query_projection(x, initialize_scales=init), initialize_scales=init,
                                    cu_seqlens=cu_s)
    keys = att.key_convolution(att.key_projection(x, initialize_scales=init), initialize_scales=init, cu_seqlens=cu_s)
    values = att.value_convolution(att.value_projection(xv, initialize_scales=init), initialize_scales=init,
                                   cu_seqlens=cu_s)
    if getattr(att, "_s44_vres_src", False):
        ctx["v_kda"] = values
    lam = getattr(att, "s44_vres", None)
    if lam is not None:
        values = values + lam.to(values.dtype) * ctx["v_kda"]
    forget_gate = att.forget_gate_projection(x, initialize_scales=init)
    beta = att.beta_projection(x, initialize_scales=init).sigmoid()
    output_gate = att.output_gate_projection(x, initialize_scales=init)
    hs = (B, T, cfg.kimi_linear_n_heads, cfg.kimi_linear_d_head)
    output, _ = pm.chunk_kda(q=queries.view(hs), k=keys.view(hs), v=values.view(hs), g=forget_gate.view(hs),
                             beta=beta, A_log=att.log_baseline_decay_rate, dt_bias=att.dt_bias,
                             use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True, cu_seqlens=cu_s)
    output = att.output_fused_norm_gate(output, output_gate.view(hs))
    output = output.view(B, T, cfg.kimi_linear_n_heads * cfg.kimi_linear_d_head)
    return att.output_projection(output, initialize_scales=init)


# ============================================================================ the depth wiring (arch.py copy)
def make_compute_last_activation(vmix: bool):
    """arch.install's compute_last_activation for mode replace, block > 0, non-hub, bf16 (no checkpointing), with
    every mixer called through attn_forward / kda_forward (and a second depth read q_v for its values if vmix)."""
    import arch
    from pysrc.model import KimiLinearAttention, rms_norm, make_rope_args, make_flex_attention_block_mask, \
        InitializeScales

    def compute_last_activation(self, input_tokens, priors, cumulative_sequence_lengths, override_window_size=None,
                                initialize_scales=InitializeScales(None, None)):
        cfg_ = self.cfg
        block_size = self._s44_block
        B, T = input_tokens.shape
        window_size = override_window_size if override_window_size is not None else cfg_.window_size
        fbm = (make_flex_attention_block_mask(cumulative_sequence_lengths=cumulative_sequence_lengths,
                                              sequence_length=T, window_size=window_size, device=input_tokens.device)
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
            hs = (B, T, cfg_.n_key_value_heads, cfg_.d_head)
            ves = [e(input_tokens, initialize_scales=initialize_scales).view(hs) for e in self.value_embeddings]
            ve_by_layer = [ves[cfg_.value_embedding_pattern[l]] if cfg_.value_embedding_pattern[l] is not None else None
                           for l in range(cfg_.n_layers)]
        else:
            ve_by_layer = [None] * cfg_.n_layers
        rope_args = make_rope_args(sequence_length=T, cfg=cfg_, device=x.device)
        cu = cumulative_sequence_lengths
        done_blocks = [x]
        partial = None
        ctx = {}

        def read(q):
            cur = [partial] if partial is not None else []
            return arch.depth_mix(done_blocks + cur, q)

        for layer, block in enumerate(self.blocks):
            if layer % block_size == 0 and partial is not None:
                done_blocks.append(partial)
                partial = None
            h = rms_norm(read(block.q_mix))
            hv = rms_norm(read(block.q_v)) if vmix and hasattr(block, "q_v") else h
            if isinstance(block.attention, KimiLinearAttention):
                out = kda_forward(block.attention, h, hv, cu, initialize_scales, ctx)
            else:
                out = attn_forward(block.attention, h, hv, cu, rope_args, ve_by_layer[layer], window_size, fbm,
                                   initialize_scales, block.layer, ctx)
            partial = out if partial is None else partial + out
            h = read(block.q_mlp)
            out = block.mlp(rms_norm(h), initialize_scales=initialize_scales)
            partial = out if partial is None else partial + out
        cur = [partial] if partial is not None else []
        return rms_norm(arch.depth_mix(done_blocks + cur, self.blocks[-1].q_final))

    return compute_last_activation


# ============================================================================ install on a loaded model
def parse_spec(s44: dict) -> set:
    return {f.strip() for f in (s44.get("spec") or "").split(",") if f.strip()}


def install_model(raw, cfgj: dict, main: bool = True) -> dict:
    """after the parent's weights are loaded: add the new parameters (function-preserving values) and the new
    forward. Returns a description."""
    import types
    import arch
    from pysrc.model import KimiLinearAttention
    s44 = cfgj.get("_slot44") or {}
    feats = parse_spec(s44)
    desc = {"features": sorted(feats)}
    if "tieK" in feats:
        import tie44
        n, saved = tie44.tie08.tie_parameters(raw, "T2K", verbose=main)
        desc["tieK"] = {"tensors": n, "params_removed": saved}
    model_feats = feats & {"sel", "vmix", "vres"}
    if not model_feats:
        return desc
    a = (cfgj.get("arch") or {}).get("attnres") or {}
    assert a.get("mode", "replace") == "replace" and int(a.get("block", 2)) > 0 and not a.get("hub"), a
    assert not cfgj.get("fmlp") and cfgj.get("phase", "bf16") == "bf16"
    raw._s44_block = int(a.get("block", 2))
    dev = next(raw.parameters()).device
    n_new = 0
    for l, b in enumerate(raw.blocks):
        is_kda = isinstance(b.attention, KimiLinearAttention)
        if "vmix" in feats and l > 0:            # layer 0 reads one source: its depth query has no effect
            b.q_v = arch.DepthQuery(b.q_mix.w.numel(), False).to(dev)
            with torch.no_grad():
                b.q_v.w.copy_(b.q_mix.w)
            n_new += b.q_v.w.numel()
        if "vres" in feats:
            if l in (0, ATTN_LAYERS[0]):            # the source layers (first KDA, first softmax layer): no lambda,
                b.attention._s44_vres_src = True    # so no unused parameter under DDP
            else:
                b.attention.s44_vres = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=dev))
                n_new += 1
        if "sel" in feats and not is_kda:
            b.attention.s44_sigma = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=dev))
            n_new += 1
    if "sel" in feats:
        SEL["impl"] = s44.get("sel_impl", SEL["impl"])
        SEL["C"] = int(s44.get("sel_C", SEL["C"]))
        SEL["G"] = int(s44.get("sel_G", SEL["G"]))
    raw.compute_last_activation = types.MethodType(make_compute_last_activation("vmix" in feats), raw)
    desc.update(new_params=n_new, sel=dict(SEL) if "sel" in feats else None)
    if main:
        print("s44: installed", desc, flush=True)
    return desc


# ============================================================================ optimizers
def beta3_at(t, b1, b3, T):
    """AdEMAMix's beta3 scheduler (half-life grows linearly from b1's to b3's over T steps)"""
    if T <= 0 or t >= T:
        return b3
    f = t / T
    l1, l3 = math.log(b1), math.log(b3)
    return min(math.exp(l1 * l3 / ((1 - f) * l3 + f * l1)), b3)


def alpha_at(t, alpha, T):
    return alpha if T <= 0 else alpha * min(t / T, 1.0)


def make_slow_muon(FastMuon):
    class SlowMuon(FastMuon):
        """FastMuon + AdEMAMix slow EMA: orthogonalise (nesterov update + alpha_t * m_slow)"""

        def _slow(self, group, ps):
            key = tuple(id(p) for p in ps)
            cache = group.setdefault("_s44_slow", {})
            ent = cache.get(key)
            if ent is not None and all(self.state[p].get("slow_buffer") is not None and
                                       self.state[p]["slow_buffer"].data_ptr() == ptr for p, ptr in ent[1]):
                return ent[0]
            stack = torch.zeros((len(ps),) + tuple(ps[0].shape), dtype=ps[0].dtype, device=ps[0].device)
            ptrs = []
            for i, p in enumerate(ps):
                st = self.state[p]
                if st.get("slow_buffer") is not None:
                    stack[i].copy_(st["slow_buffer"])
                st["slow_buffer"] = stack[i]
                ptrs.append((p, stack[i].data_ptr()))
            cache[key] = (stack, ptrs)
            return stack

        def state_dict(self):
            sd = super().state_dict()
            for g in sd["param_groups"]:
                g.pop("_s44_slow", None)
            return sd

        @torch.no_grad()
        def step(self, closure=None):
            from torch.optim._muon import _adjust_lr
            for group in self.param_groups:
                lr, wd, mom = group["lr"], group["weight_decay"], group["momentum"]
                a, b, c = group["ns_coefficients"]
                eps = group["eps"]
                t = int(group.get("s44_t", 0))
                al = alpha_at(t, group["s44_alpha"], group["s44_warm"])
                b3 = beta3_at(t, mom, group["s44_beta3"], group["s44_warm"])
                for ps, transposed, buf in self._groups(group):
                    grads = torch.stack([p.grad for p in ps])
                    slow = self._slow(group, ps)
                    buf.lerp_(grads, 1 - mom)
                    slow.lerp_(grads, 1 - b3)
                    upd = grads.lerp(buf, mom) if group["nesterov"] else buf
                    upd = upd + al * slow
                    x = upd.bfloat16()
                    if transposed:
                        x = x.transpose(1, 2)
                    nrm = torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True).clamp(min=eps)
                    x = x / nrm
                    for _ in range(group["ns_steps"]):
                        gm = torch.bmm(x, x.transpose(1, 2))
                        gu = torch.baddbmm(gm, gm, gm, beta=b, alpha=c)
                        x = torch.baddbmm(x, gu, x, beta=a)
                    if transposed:
                        x = x.transpose(1, 2)
                    adj = _adjust_lr(lr, group["adjust_lr_fn"], ps[0].shape)
                    torch._foreach_mul_(ps, 1 - lr * wd)
                    torch._foreach_add_(ps, list(x.unbind(0)), alpha=-adj)
                group["s44_t"] = t + 1
            return None
    return SlowMuon


class AdEMAMixW(torch.optim.Optimizer):
    """AdamW (decoupled wd, bias-corrected) + AdEMAMix slow EMA: p -= lr * ((m/bc1 + alpha_t m2) / (sqrt(v/bc2)+eps))"""

    def __init__(self, params, lr, betas, weight_decay, eps=1e-8, alpha=5.0, beta3=0.9999, warm=0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay, eps=eps, s44_alpha=alpha,
                                      s44_beta3=beta3, s44_warm=warm, s44_t=0))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            t = int(g["s44_t"]) + 1
            al = alpha_at(t - 1, g["s44_alpha"], g["s44_warm"])
            b3 = beta3_at(t - 1, b1, g["s44_beta3"], g["s44_warm"])
            bc1, bc2 = 1 - b1 ** t, 1 - b2 ** t
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                    st["exp_avg_slow"] = torch.zeros_like(p, dtype=torch.float32)
                gr = p.grad.float()
                st["exp_avg"].lerp_(gr, 1 - b1)
                st["exp_avg_sq"].mul_(b2).addcmul_(gr, gr, value=1 - b2)
                st["exp_avg_slow"].lerp_(gr, 1 - b3)
                den = (st["exp_avg_sq"] / bc2).sqrt_().add_(g["eps"])
                num = st["exp_avg"] / bc1 + al * st["exp_avg_slow"]
                pf = p.float().mul_(1 - g["lr"] * g["weight_decay"]).addcdiv_(num, den, value=-g["lr"])
                p.copy_(pf.to(p.dtype))
            g["s44_t"] = t
        return None


def patch_optimizers(s44: dict, main: bool = True):
    """wrap pysrc.optimizer.make_optimizers (rx7q imports it at its own import time: call before running rx7q)"""
    import pysrc.optimizer as po
    feats = parse_spec(s44)
    if not feats & {"adm", "wd"}:
        return
    orig = po.make_optimizers

    def make_optimizers(model, cfg):
        if "wd" in feats:
            cfg = dataclasses.replace(cfg, second_order_config=dataclasses.replace(
                cfg.second_order_config, weight_decay=float(s44["muon_wd"])))
        opts = orig(model, cfg)
        if "adm" in feats:
            import fastmuon
            so = opts.second_order
            assert isinstance(so, fastmuon.FastMuon), "adm needs fastmuon"
            so.__class__ = make_slow_muon(fastmuon.FastMuon)
            for g in so.param_groups:
                g.update(s44_alpha=float(s44["adm_alpha"]), s44_beta3=float(s44["adm_beta3"]),
                         s44_warm=int(s44["adm_warm"]), s44_t=0)
            ac = cfg.adamw_config
            params = [p for g in opts.adamw.param_groups for p in g["params"]]
            aw = AdEMAMixW(params, lr=ac.base_learning_rate, betas=tuple(ac.betas), weight_decay=ac.weight_decay,
                           alpha=float(s44["adm_alpha"]), beta3=float(s44["adm_beta3"]), warm=int(s44["adm_warm"]))
            opts = po.Optimizers(second_order=so, adamw=aw, cfg=opts.cfg)
        if main:
            print("s44: optimizers", {k: s44.get(k) for k in ("muon_wd", "adm_alpha", "adm_beta3", "adm_warm")},
                  "muon wd", opts.second_order.param_groups[0]["weight_decay"], type(opts.second_order).__name__,
                  type(opts.adamw).__name__, flush=True)
        return opts

    po.make_optimizers = make_optimizers
