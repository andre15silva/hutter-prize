"""cpu31.py: run the cmix-neif transformer (upstream rx3a model, AttnRes arch, paket inputs) forward AND backward
on CPU, in plain PyTorch, for slot 31's weight-gradient measurements.

The GPU model uses Triton kernels (fla chunk_kda, FusedRMSNormGated, causal_conv1d, fused AttnRes) and
flex attention.  This module replaces each with a pure-PyTorch equivalent of the same semantics
(pysrc/kda_reference.py documents them, validated by upstream against the kernels):

  chunk_kda          -> kda_chunked(): exact chunked form of the per-step recurrence (chunk 16, all chunks in
                        parallel, one linear scan over chunks), checked against kda_recurrent_reference in fp64
  FusedRMSNormGated  -> rmsnorm(x) * w * sigmoid(gate), eps 1e-5
  causal_conv1d      -> shifted sums with document-start masks, then SiLU
  flex attention     -> windowed block attention (sdpa per query block, causal & window & same-document mask)
  AttnRes fused      -> arch IMPL "naive" (upstream's own python loop)

Usage: import cpu31 first (it patches pysrc.model), then cpu31.build(cfg_path, state_path, qrow_npz).
"""
from __future__ import annotations

import json
import os
import sys

import torch
import torch.nn.functional as F

T3 = os.environ.get("HP_T3") or os.path.join(os.environ["HP_TRAIN"], "3_train")
sys.path.insert(0, os.path.join(T3, "tree"))
import rx3a  # noqa: E402  (puts TFT_TREE on sys.path)
import pysrc.model as PM  # noqa: E402
import pysrc.attention_function as PAF  # noqa: E402

L2NORM_EPS = 1e-6
NORM_GATE_EPS = 1e-5
CH = 16


# ------------------------------------------------------------------ KDA
def _doc_bounds(cu, T):
    if cu is None:
        return [0, T]
    b = [int(x) for x in cu.tolist()]
    assert b[0] == 0 and b[-1] == T, (b[:3], b[-3:], T)
    return b


def _chunk_index(bounds, C, device):
    """gather index [NC, C] into positions (T = pad slot) and a reset flag per chunk (first chunk of a document)"""
    T = bounds[-1]
    idx, reset = [], []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if e <= s:
            continue
        n = (e - s + C - 1) // C
        r = torch.arange(s, s + n * C, device=device)
        r = torch.where(r < e, r, torch.full_like(r, T))
        idx.append(r.view(n, C))
        reset += [1] + [0] * (n - 1)
    return torch.cat(idx, 0), torch.tensor(reset, dtype=torch.bool, device=device)


def kda_chunked(q, k, v, g, beta, A_log, dt_bias, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=True,
                cu_seqlens=None, scale=None, **kw):
    assert use_qk_l2norm_in_kernel and use_gate_in_kernel
    B, T, H, K = q.shape
    assert B == 1
    Vd = v.shape[-1]
    if scale is None:
        scale = K ** -0.5
    dt = torch.float32
    q, k, v, g, beta = q[0].to(dt), k[0].to(dt), v[0].to(dt), g[0].to(dt), beta[0].to(dt)
    x = g + dt_bias.view(H, K).to(dt)
    sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(torch.clamp(x, max=20.0))))
    gate = -torch.exp(A_log.to(dt)).view(H, 1) * sp                       # [T,H,K] <= 0
    qn = q / torch.sqrt(q.square().sum(-1, keepdim=True) + L2NORM_EPS) * scale
    kn = k / torch.sqrt(k.square().sum(-1, keepdim=True) + L2NORM_EPS)

    bounds = _doc_bounds(cu_seqlens, T)
    idx, reset = _chunk_index(bounds, CH, q.device)
    NC = idx.shape[0]

    def gat(t):  # [T, ...] -> [NC, C, ...] with zero padding
        tp = torch.cat([t, t.new_zeros((1,) + t.shape[1:])], 0)
        return tp[idx]

    Q, Kc, Vc, G, Bc = gat(qn), gat(kn), gat(v), gat(gate), gat(beta)    # [NC,C,H,*]
    Q, Kc, Vc, G = (t.permute(0, 2, 1, 3) for t in (Q, Kc, Vc, G))        # [NC,H,C,*]
    Bc = Bc.permute(0, 2, 1)                                              # [NC,H,C]
    b = G.cumsum(2)                                                       # [NC,H,C,K]
    diff = b.unsqueeze(3) - b.unsqueeze(2)                                # [NC,H,t,s,K] = b_t - b_s
    tri_le = torch.tril(torch.ones(CH, CH, dtype=torch.bool, device=q.device))
    tri_lt = torch.tril(torch.ones(CH, CH, dtype=torch.bool, device=q.device), -1)
    E = torch.exp(torch.where(tri_le.view(1, 1, CH, CH, 1), diff, torch.full_like(diff, -float("inf"))))
    Akk = torch.einsum("nhtd,nhsd,nhtsd->nhts", Kc, Kc, E) * Bc.unsqueeze(-1)
    Akk = Akk * tri_lt
    Aqk = torch.einsum("nhtd,nhsd,nhtsd->nhts", Q, Kc, E)                 # s <= t (E is 0 above)
    Gam = torch.exp(b)                                                    # [NC,H,C,K]
    M = Akk + torch.eye(CH, device=q.device, dtype=dt)
    rhs = torch.cat([Bc.unsqueeze(-1) * Vc, Bc.unsqueeze(-1) * (Gam * Kc)], -1)   # [NC,H,C,V+K]
    sol = torch.linalg.solve_triangular(M, rhs, upper=False, unitriangular=True)
    Ub, Wb = sol[..., :Vd], sol[..., Vd:]
    O_intra = Aqk @ Ub                                                    # [NC,H,C,V]
    Qd = Gam * Q - Aqk @ Wb                                               # [NC,H,C,K]
    Kd = Kc * torch.exp(b[:, :, -1:, :] - b)                              # [NC,H,C,K]
    KdT = Kd.transpose(-1, -2)                                            # [NC,H,K,C]
    Mst = torch.diag_embed(Gam[:, :, -1, :]) - KdT @ Wb                   # [NC,H,K,K]
    Nst = KdT @ Ub                                                        # [NC,H,K,V]
    S = q.new_zeros(H, K, Vd)
    Ss = []
    rl = reset.tolist()
    Ml, Nl = Mst.unbind(0), Nst.unbind(0)   # one UnbindBackward instead of a full-size SelectBackward per chunk
    for c in range(NC):
        if rl[c]:
            S = q.new_zeros(H, K, Vd)
        Ss.append(S)
        S = Ml[c] @ S + Nl[c]
    S0 = torch.stack(Ss, 0)                                               # [NC,H,K,V]
    O = O_intra + Qd @ S0                                                 # [NC,H,C,V]
    O = O.permute(0, 2, 1, 3).reshape(NC * CH, H, Vd)
    flat = idx.reshape(-1)
    keep = flat < T
    out = O.new_zeros(T, H, Vd)
    out = out.index_copy(0, flat[keep], O[keep])
    return out.unsqueeze(0).to(v.dtype), None


# ------------------------------------------------------------------ conv, norm-gate
def _pos_in_doc(cu, T, device):
    bounds = _doc_bounds(cu, T)
    ar = torch.arange(T, device=device)
    mark = torch.zeros(T, dtype=torch.long, device=device)
    for s in bounds[:-1]:
        if s < T:
            mark[s] = s
    return ar - torch.cummax(mark, 0)[0]   # position minus the latest document start


def causal_conv1d_cpu(x, weight, bias=None, activation="silu", cu_seqlens=None, **kw):
    assert activation == "silu" and bias is None
    B, T, D = x.shape
    W = weight.shape[-1]
    pos = _pos_in_doc(cu_seqlens, T, x.device)
    acc = None
    for j in range(W):
        sh = W - 1 - j
        xs = x[0] if sh == 0 else torch.cat([x.new_zeros(sh, D), x[0, :-sh]], 0)
        if sh:
            xs = xs * (pos >= sh).to(x.dtype).unsqueeze(-1)
        t = weight[:, j].to(x.dtype) * xs
        acc = t if acc is None else acc + t
    return (acc * torch.sigmoid(acc)).unsqueeze(0), None


def norm_gate_forward(self, x, o, residual=None, prenorm=False, residual_in_fp32=False):
    assert residual is None and not prenorm and self.activation == "sigmoid"
    xf = x.float()
    rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
    y = xf * rstd * self.weight.float()
    return (y * torch.sigmoid(o.float())).to(x.dtype)


# ------------------------------------------------------------------ attention
QB = 512


def attention_cpu(args):
    q, k, v = args.queries, args.keys, args.values                       # [1,T,H,D]
    B, T, H, D = q.shape
    W = args.window_size
    W = int(W) if W is not None else T
    cu = args.cumulative_sequence_lengths
    doc = torch.zeros(T, dtype=torch.long, device=q.device)
    if cu is not None:
        b = cu[0].to(torch.long)
        doc = (torch.arange(T, device=q.device).unsqueeze(-1) >= b[1:-1].unsqueeze(0)).sum(-1) if b.numel() > 2 else doc
    qt, kt, vt = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)  # [1,H,T,D]
    outs = []
    pos = torch.arange(T, device=q.device)
    for s in range(0, T, QB):
        e = min(T, s + QB)
        ks = max(0, s - W + 1)
        qp, kp = pos[s:e].unsqueeze(-1), pos[ks:e].unsqueeze(0)
        m = (kp <= qp) & (qp - kp < W) & (doc[s:e].unsqueeze(-1) == doc[ks:e].unsqueeze(0))
        o = F.scaled_dot_product_attention(qt[:, :, s:e], kt[:, :, ks:e], vt[:, :, ks:e], attn_mask=m,
                                           scale=args.scale, enable_gqa=H != k.shape[2])
        outs.append(o)
    return torch.cat(outs, 2).transpose(1, 2)


# ------------------------------------------------------------------ install
def install():
    PM.chunk_kda = kda_chunked
    PM.causal_conv1d = causal_conv1d_cpu
    PM.FusedRMSNormGated.forward = norm_gate_forward
    PM.attention_function = attention_cpu
    PAF.attention_function = attention_cpu


install()


def build(cfg_path, state_path, qrow_npz=None):
    """the strict (fp32 phase) model on CPU, attention via attention_cpu, AttnRes naive"""
    cfgj = json.load(open(cfg_path))
    cfgj.setdefault("arch", {}).setdefault("attnres", {})["impl"] = "naive"
    cfgj.setdefault("overrides", {})["attention_implementation"] = "sdpa"
    dev = torch.device("cpu")
    raw, cfg = rx3a.build_model(cfgj, "fp32", dev, False)
    import arch as ARCH
    ARCH.IMPL = "naive"
    rx3a.load_init(raw, state_path, True, dev, False)
    if qrow_npz:
        rx3a.install_mixed(raw, qrow_npz, False)
    raw.eval()
    return raw, cfg


def weight_quantizers(raw):
    """(param name, owning module, quantizer) for every non-batched weight quantizer"""
    mods = dict(raw.named_modules())
    out = []
    for name, mod in mods.items():
        if name.endswith(".quantize_weight") and not getattr(mod, "batched", False):
            owner = mods[name[: -len(".quantize_weight")]]
            out.append((name[: -len(".quantize_weight")] + ".weight", owner, mod))
    return out


def bypass_weight_quant(raw):
    """weights are used as stored (no rounding): the stored weights must already be q*s for the strict model"""
    for _, _, qm in weight_quantizers(raw):
        qm.forward = lambda input, initialize_scales_steps=None, return_ints=False: input
