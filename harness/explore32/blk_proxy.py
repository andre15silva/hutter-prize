"""Slot 32 CPU proxy: a scaled-down replica of the cmix-neif 2.0 transformer, trained to (near) convergence on an
enwik9 slice of the real coder stream (C40 package tokens + the real PPMd prior), scored in-sample.

Replica: [KDA, KDA, KDA, attention] x R, KDA = Kimi Delta Attention (q/k/v short conv + SiLU, per-channel decay
gate via low-rank projection, beta, low-rank output gate + RMSNormGated), softmax attention with 1 KV head, QK
RMSNorm with gain, RoPE, value embeddings on the attention layers, ReLU^2 MLP, Attention Residuals ("replace", block
of 2 layers), PPMd prior embedding (clamped mean-zero log-probs) and prior logit mixing head, logit soft cap 15.
Not replicated: inserted rows, match channel, quantisation, Muon.

Block-design variants (flags): --gate {none,head,elem,full} output gate on the softmax-attention layers;
--canon {none,mlp,attn,both} residual depthwise causal conv (k=4, zero init) on the sub-layer input;
--sconv_attn: KDA-style q/k/v short conv (+SiLU) in the softmax-attention layers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PRI = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/neif2-c40/priors/"
V = 208


def rms(x):
    return F.rms_norm(x, (x.size(-1),))


def l2n(x):
    return x / torch.sqrt(x.square().sum(-1, keepdim=True) + 1e-6)


class LowRank(nn.Module):
    def __init__(self, d_in, r, d_out, zero_out=False):
        super().__init__()
        self.a = nn.Linear(d_in, r, bias=False)
        self.b = nn.Linear(r, d_out, bias=False)
        if zero_out:
            nn.init.zeros_(self.b.weight)

    def forward(self, x):
        return self.b(self.a(x))


class DWConv(nn.Module):
    """depthwise causal conv, kernel k; silu=True: KDA form; residual=True: x + conv(x) with zero init (canon)"""

    def __init__(self, d, k=4, silu=True, residual=False):
        super().__init__()
        self.k, self.silu, self.residual = k, silu, residual
        self.w = nn.Parameter(torch.zeros(d, 1, k))
        if not residual:
            nn.init.kaiming_uniform_(self.w.view(d, k))

    def forward(self, x):  # [B,T,D]
        y = F.conv1d(F.pad(x.transpose(1, 2), (self.k - 1, 0)), self.w, groups=x.size(-1)).transpose(1, 2)
        if self.silu:
            y = F.silu(y)
        return x + y if self.residual else y


def kda_chunk(q, k, v, g, beta, C=16, factor=True):
    """chunked KDA (delta rule with per-channel decay), autograd-safe. q,k,v,g: [B,T,H,K]; beta: [B,T,H]"""
    B, T, H, K = q.shape
    N = T // C
    q = l2n(q) * K ** -0.5
    k = l2n(k)
    rs = lambda x: x.reshape(B, N, C, H, -1).permute(0, 3, 1, 2, 4)  # [B,H,N,C,*]
    q, k, v, g = rs(q), rs(k), rs(v), rs(g)
    beta = beta.reshape(B, N, C, H).permute(0, 3, 1, 2)  # [B,H,N,C]
    G = g.cumsum(-2)
    ii = torch.arange(C)
    incl = (ii[:, None] >= ii[None, :])
    strict = (ii[:, None] > ii[None, :])
    if factor:
        # e^{G_i - G_j} = e^{G_i - Gr} e^{Gr - G_j} with Gr = mid-chunk reference; per-step g >= -5 (clamped by the
        # caller) and C <= 16 keep every factor below e^40 (masked entries are finite too)
        Gr = G[:, :, :, C // 2 - 1:C // 2]
        kp, km = k * (G - Gr).exp(), k * (Gr - G).exp()
        KK = torch.where(incl, kp @ km.transpose(-1, -2), 0.0)
        QK = torch.where(incl, (q * (G - Gr).exp()) @ km.transpose(-1, -2), 0.0)
    else:
        diff = (G.unsqueeze(-2) - G.unsqueeze(-3)).masked_fill(~incl[:, :, None], -60.0)  # [B,H,N,C,C,K]
        E = diff.exp()
        KK = torch.einsum("bhnik,bhnjk,bhnijk->bhnij", k, k, E)
        QK = torch.einsum("bhnik,bhnjk,bhnijk->bhnij", q, k, E) * incl
    A = beta.unsqueeze(-1) * KK * strict
    I = torch.eye(C).expand_as(A)
    X = torch.linalg.solve_triangular(I + A, I, upper=False, unitriangular=True)
    X = X * beta.unsqueeze(-2)
    W = X @ (G.exp() * k)
    U = X @ v
    S = q.new_zeros(B, H, K, v.size(-1))
    outs = []
    for n in range(N):
        vi = U[:, :, n] - W[:, :, n] @ S
        Gn = G[:, :, n]
        outs.append((q[:, :, n] * Gn.exp()) @ S + QK[:, :, n] @ vi)
        last = Gn[:, :, -1:]  # [B,H,1,K]
        S = S * last.transpose(-1, -2).exp() + ((last - Gn).exp() * k[:, :, n]).transpose(-1, -2) @ vi
    o = torch.stack(outs, 2)  # [B,H,N,C,V]
    return o.permute(0, 2, 3, 1, 4).reshape(B, T, H, -1)


def kda_recurrent(q, k, v, g, beta):
    B, T, H, K = q.shape
    q = l2n(q) * K ** -0.5
    k = l2n(k)
    S = q.new_zeros(B, H, K, v.size(-1))
    o = []
    for t in range(T):
        S = S * g[:, t].exp().unsqueeze(-1)
        kt = k[:, t]
        S = S + torch.einsum("bhk,bhv->bhkv", beta[:, t, :, None] * kt, v[:, t] - (kt.unsqueeze(-1) * S).sum(-2))
        o.append(torch.einsum("bhk,bhkv->bhv", q[:, t], S))
    return torch.stack(o, 1)


class KDA(nn.Module):
    def __init__(self, d, H, dh, a):
        super().__init__()
        self.H, self.dh = H, dh
        self.q, self.k, self.v = (nn.Linear(d, H * dh, bias=False) for _ in range(3))
        self.cq, self.ck, self.cv = (DWConv(H * dh) for _ in range(3))
        self.f = LowRank(d, dh, H * dh)
        self.beta = nn.Linear(d, H, bias=False)
        self.A_log = nn.Parameter(torch.empty(H).uniform_(1, 16).log())
        dt = torch.exp(torch.rand(H * dh) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.og = LowRank(d, dh, H * dh)
        self.gn = nn.Parameter(torch.ones(dh))
        self.o = nn.Linear(H * dh, d, bias=False)
        self.chunk = a.chunk

    def forward(self, x):
        B, T, _ = x.shape
        hs = (B, T, self.H, self.dh)
        q = self.cq(self.q(x)).view(hs)
        k = self.ck(self.k(x)).view(hs)
        v = self.cv(self.v(x)).view(hs)
        graw = self.f(x).view(hs) + self.dt_bias.view(self.H, self.dh)
        g = (-self.A_log.exp().view(self.H, 1) * F.softplus(graw)).clamp(min=-5.0)
        beta = self.beta(x).sigmoid()
        o = kda_chunk(q, k, v, g, beta, self.chunk)
        o = rms(o) * self.gn * torch.sigmoid(self.og(x).view(hs))
        return self.o(o.reshape(B, T, -1))


def rope(x, cos, sin):  # x [B,T,H,D]
    d = x.size(-1) // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class Attn(nn.Module):
    def __init__(self, d, H, dh, a):
        super().__init__()
        self.H, self.dh = H, dh
        self.q = nn.Linear(d, H * dh, bias=False)
        self.k = nn.Linear(d, dh, bias=False)
        self.v = nn.Linear(d, dh, bias=False)
        self.qg = nn.Parameter(torch.ones(H * dh))
        self.kg = nn.Parameter(torch.ones(dh))
        self.vec = nn.Parameter(torch.tensor([0.5, 0.5]))
        self.o = nn.Linear(H * dh, d, bias=False)
        self.gate = a.gate
        if a.gate == "head":
            self.g = nn.Linear(d, H, bias=False)
        elif a.gate == "elem":
            self.g = LowRank(d, dh, H * dh)
        elif a.gate == "full":
            self.g = nn.Linear(d, H * dh, bias=False)
        self.sconv = a.sconv_attn
        if self.sconv == 1:  # KDA form: conv + SiLU, random init (not function-preserving)
            self.cq, self.ck, self.cv = DWConv(H * dh), DWConv(dh), DWConv(dh)
        elif self.sconv == 2:  # residual, zero init, no SiLU (function-preserving insertion)
            self.cq, self.ck, self.cv = (DWConv(n, silu=False, residual=True) for n in (H * dh, dh, dh))

    def forward(self, x, ve, cos, sin):
        B, T, _ = x.shape
        q, k, v = self.q(x), self.k(x), self.v(x)
        if self.sconv:
            q, k, v = self.cq(q), self.ck(k), self.cv(v)
        q = q.view(B, T, self.H, self.dh)
        k = k.view(B, T, 1, self.dh)
        v = v.view(B, T, 1, self.dh)
        v = self.vec[0] * v + self.vec[1] * ve.view(B, T, 1, self.dh)
        q = rms(q) * self.qg.view(self.H, self.dh)
        k = rms(k) * self.kg
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2).expand(B, self.H, T, self.dh),
                                           v.transpose(1, 2).expand(B, self.H, T, self.dh), is_causal=True)
        y = y.transpose(1, 2)  # [B,T,H,dh]
        if self.gate == "head":
            y = y * torch.sigmoid(self.g(x)).unsqueeze(-1)
        elif self.gate in ("elem", "full"):
            y = y * torch.sigmoid(self.g(x)).view(B, T, self.H, self.dh)
        return self.o(y.reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, d, m):
        super().__init__()
        self.up = nn.Linear(d, m, bias=False)
        self.down = nn.Linear(m, d, bias=False)

    def forward(self, x):
        return self.down(F.relu(self.up(x)).square())


class Model(nn.Module):
    def __init__(self, a):
        super().__init__()
        d, H = a.d, 3
        dh = d // H
        self.a = a
        self.emb = nn.Embedding(V, d)
        self.prev = nn.ModuleList([nn.Embedding(V, d) for _ in range(2)]) if a.prev else None
        self.pemb = nn.Linear(V, d, bias=False)
        pattern = [(i % 4) == 3 for i in range(a.L)]
        self.is_attn = pattern
        n_ve = sum(pattern)
        self.ve = nn.ModuleList([nn.Embedding(V, dh) for _ in range(n_ve)])
        self.mixers = nn.ModuleList([Attn(d, H, dh, a) if p else KDA(d, H, dh, a) for p in pattern])
        self.mlps = nn.ModuleList([MLP(d, a.m) for _ in range(a.L)])
        cm = a.canon in ("mlp", "both")
        ca = a.canon in ("attn", "both")
        self.can_a = nn.ModuleList([DWConv(d, silu=False, residual=True) for _ in range(a.L)]) if ca else None
        self.can_m = nn.ModuleList([DWConv(d, silu=False, residual=True) for _ in range(a.L)]) if cm else None
        # AttnRes queries: one per sub-layer + final
        self.arq = nn.Parameter(torch.zeros(2 * a.L + 1, d))
        self.unemb = nn.Linear(d, V, bias=False)
        self.mixhead = nn.Linear(d, 1, bias=False)
        nn.init.zeros_(self.mixhead.weight)
        theta = 1.0 / (10000 ** (torch.arange(0, dh // 2) / (dh // 2)))
        pos = torch.arange(a.T)[:, None] * theta[None]
        self.register_buffer("cos", pos.cos()[None, :, None, :], persistent=False)
        self.register_buffer("sin", pos.sin()[None, :, None, :], persistent=False)

    @staticmethod
    def depth_mix(srcs, w):
        lg = torch.stack([(s @ w) * torch.rsqrt(s.square().mean(-1) + 1e-6) for s in srcs], 0)
        p = lg.softmax(0)
        out = p[0].unsqueeze(-1) * srcs[0]
        for i in range(1, len(srcs)):
            out = out + p[i].unsqueeze(-1) * srcs[i]
        return out

    def forward(self, tok, prior_lp):
        a = self.a
        x0 = self.emb(tok) + self.pemb(prior_lp)
        if self.prev is not None:
            p1 = F.pad(tok, (1, 0))[:, :-1]
            p2 = F.pad(tok, (2, 0))[:, :-2]
            x0 = x0 + self.prev[0](p1) + self.prev[1](p2)
        blocks = [x0]
        partial = None
        sub = 0
        ive = 0
        for l in range(a.L):
            for kind in ("mix", "mlp"):
                srcs = blocks + ([partial] if partial is not None else [])
                h = self.depth_mix(srcs, self.arq[sub])
                h = rms(h)
                if kind == "mix":
                    if self.can_a is not None:
                        h = self.can_a[l](h)
                    if self.is_attn[l]:
                        o = self.mixers[l](h, self.ve[ive](tok), self.cos, self.sin)
                        ive += 1
                    else:
                        o = self.mixers[l](h)
                else:
                    if self.can_m is not None:
                        h = self.can_m[l](h)
                    o = self.mlps[l](h)
                partial = o if partial is None else partial + o
                sub += 1
            if (l + 1) % a.block == 0:
                blocks.append(partial)
                partial = None
        srcs = blocks + ([partial] if partial is not None else [])
        x = rms(self.depth_mix(srcs, self.arq[sub]))
        logits = self.unemb(x)
        logits = 15.0 * torch.tanh(logits / 15.0)
        w = F.softplus(self.mixhead(x) + 0.5413248546129181)
        return logits + w * prior_lp


def load_data(a):
    b = np.fromfile(PRI + "ppmd-bytes.uint8", dtype=np.uint8)
    p = np.memmap(PRI + "ppmd-probs.float16", dtype=np.float16, mode="r").reshape(-1, V)
    n_win = a.ntok // a.T
    s = a.start
    tok = torch.from_numpy(b[s:s + n_win * a.T].astype(np.int64)).view(n_win, a.T)
    tgt = torch.from_numpy(b[s + 1:s + 1 + n_win * a.T].astype(np.int64)).view(n_win, a.T)
    lp = np.log(np.maximum(p[s:s + n_win * a.T].astype(np.float32), 1e-30)).clip(min=a.cap)
    lp -= lp.mean(-1, keepdims=True)
    pri = torch.from_numpy(lp).view(n_win, a.T, V)
    return tok, tgt, pri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--m", type=int, default=512)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--block", type=int, default=2)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--ntok", type=int, default=2_000_000)
    ap.add_argument("--start", type=int, default=16_000_000)
    ap.add_argument("--cap", type=float, default=-16.0)
    ap.add_argument("--prev", type=int, default=1)
    ap.add_argument("--gate", default="none")
    ap.add_argument("--canon", default="none")
    ap.add_argument("--sconv_attn", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dseed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--selftest", type=int, default=0)
    ap.add_argument("--save", default="")
    ap.add_argument("--init", default="")
    ap.add_argument("--warm_frac", type=float, default=0.02)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.selftest:
        torch.manual_seed(0)
        B, T, H, K = 2, 64, 3, 16
        q, k, v = (torch.randn(B, T, H, K, dtype=torch.float64) for _ in range(3))
        g = -torch.rand(B, T, H, K, dtype=torch.float64) * 2
        beta = torch.rand(B, T, H, dtype=torch.float64)
        torch.set_default_dtype(torch.float64)
        o2 = kda_recurrent(q, k, v, g, beta)
        for f in (False, True):
            o1 = kda_chunk(q, k, v, g, beta, C=16, factor=f)
            print("kda chunk(factor=%s) vs recurrent max abs diff" % f, (o1 - o2).abs().max().item())
        g = (-torch.rand(B, T, H, K) * 8).clamp(min=-5.0)
        o2 = kda_recurrent(q, k, v, g, beta)
        o1 = kda_chunk(q, k, v, g, beta, C=16, factor=True)
        print("strong decay, factor: max abs diff", (o1 - o2).abs().max().item())
        return
    torch.manual_seed(a.seed)
    tok, tgt, pri = load_data(a)
    n_win = tok.size(0)
    model = Model(a)
    if a.init:
        missing, unexpected = model.load_state_dict(torch.load(a.init), strict=False)
        print("init from", a.init, "new params:", missing, "unexpected:", unexpected, flush=True)
        assert not unexpected
    n_par = sum(p.numel() for p in model.parameters())
    print(f"params {n_par} windows {n_win} tokens {n_win * a.T}", flush=True)
    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (decay if p.ndim >= 2 and "arq" not in n_ else no_decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), eps=1e-8)
    steps_per_ep = n_win // a.bs
    total = steps_per_ep * a.epochs
    warm = max(1, int(a.warm_frac * total))

    def lr_at(s):
        if s < warm:
            return a.lr * (s + 1) / warm
        pr = (s - warm) / max(1, total - warm)
        return a.lr * (0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * pr)))

    gen = torch.Generator().manual_seed(1000 + a.dseed)
    step = 0
    log = []
    t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(n_win, generator=gen)
        tl, tn = 0.0, 0
        model.train()
        for i in range(steps_per_ep):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            for gr in opt.param_groups:
                gr["lr"] = lr_at(step)
            logits = model(tok[idx], pri[idx])
            loss = F.cross_entropy(logits.reshape(-1, V), tgt[idx].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
            tn += 1
            step += 1
            if a.max_steps and step >= a.max_steps:
                el = time.time() - t0
                print(f"timing: {step} steps {el:.1f}s -> {step * a.bs * a.T / el:.0f} tok/s, loss {tl / tn / math.log(2):.4f}")
                return
        rec = {"epoch": ep + 1, "train_bits": tl / tn / math.log(2), "elapsed": time.time() - t0}
        log.append(rec)
        print(json.dumps(rec), flush=True)
    # final in-sample evaluation (all windows, all positions)
    model.eval()
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for i in range(0, n_win, 32):
            lg = model(tok[i:i + 32], pri[i:i + 32])
            tot += F.cross_entropy(lg.reshape(-1, V), tgt[i:i + 32].reshape(-1), reduction="sum").item()
            cnt += tgt[i:i + 32].numel()
        ppmd = F.cross_entropy(pri.reshape(-1, V), tgt.reshape(-1), reduction="sum").item() / cnt
    res = {"args": vars(a), "params": n_par, "final_bits": tot / cnt / math.log(2), "ppmd_bits": ppmd / math.log(2),
           "log": log, "elapsed": time.time() - t0}
    print("FINAL", json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)
    if a.save:
        torch.save(model.state_dict(), a.save)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f)


if __name__ == "__main__":
    main()
