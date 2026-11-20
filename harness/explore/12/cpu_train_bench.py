#!/usr/bin/env python3
"""cpu_train_bench.py: rows/s of forward+backward(+optimizer) training on ONE CPU thread for a model with the
geometry of the cmix-neif 2.0 transformer (d 192, 16 layers = [KDA,KDA,KDA,windowed attn] x 4, 3 heads of 64,
1 KV head in attention, MLP 1024 ReLU^2, 208-way head + 208->192 prior embedding, ~9.3 M parameters).

Purpose (slot 12): the budget of a compressor-side fine-tune. comp9 has ~5.3 h spare plus ~6 h from batching its
transformer (slot 08), i.e. ~11 h of one core; how many training rows is that?

Not the real model (no attention residual mixing, no value embeddings, no fast-weight head); same matmul shapes,
KDA via fla's naive_chunk_kda (pure PyTorch), fake int4 quantisation (STE) on the linear weights if --qat.
Usage: python cpu_train_bench.py [--seq 2048] [--steps 6] [--qat] [--threads 1]
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from fla.ops.kda.naive import naive_chunk_kda

ap = argparse.ArgumentParser()
ap.add_argument("--seq", type=int, default=2048)
ap.add_argument("--steps", type=int, default=6)
ap.add_argument("--qat", action="store_true")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--bf16", action="store_true")
ap.add_argument("--nokda", action="store_true", help="skip the KDA recurrence (o = v): matmul-bound upper bound")
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(0)
D, H, HD, MLP, V = 192, 3, 64, 1024, 208


def fq(w):  # per-row int4 fake quantisation, straight-through
    if not a.qat:
        return w
    s = w.abs().amax(1, keepdim=True).clamp_min(1e-8) / 7
    return w + ((w / s).round().clamp(-7, 7) * s - w).detach()


class Lin(nn.Linear):
    def forward(self, x):
        return F.linear(x, fq(self.weight))


class KDA(nn.Module):
    def __init__(s):
        super().__init__()
        s.q, s.k, s.v, s.o = Lin(D, D, False), Lin(D, D, False), Lin(D, D, False), Lin(D, D, False)
        s.g1, s.g2 = Lin(D, HD, False), Lin(HD, D, False)   # low-rank decay gate
        s.b = Lin(D, H, False)

    def forward(s, x):
        B, T, _ = x.shape
        sh = lambda t: t.view(B, T, H, HD)
        q, k, v = sh(F.silu(s.q(x))), sh(F.silu(s.k(x))), sh(F.silu(s.v(x)))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        g = -F.softplus(sh(s.g2(s.g1(x))))
        beta = torch.sigmoid(s.b(x))
        o = v * beta[..., None] + 0 * (q + k + g) if a.nokda else naive_chunk_kda(q, k, v, g, beta)[0]
        return s.o(o.reshape(B, T, D))


class Attn(nn.Module):
    def __init__(s):
        super().__init__()
        s.q, s.k, s.v, s.o = Lin(D, D, False), Lin(D, HD, False), Lin(D, HD, False), Lin(D, D, False)

    def forward(s, x):
        B, T, _ = x.shape
        q = s.q(x).view(B, T, H, HD).transpose(1, 2)
        k = s.k(x).view(B, T, 1, HD).transpose(1, 2).expand(B, H, T, HD)
        v = s.v(x).view(B, T, 1, HD).transpose(1, 2).expand(B, H, T, HD)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # window 2048 >= seq: causal == windowed
        return s.o(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(s, mix):
        super().__init__()
        s.mix, s.n1, s.n2 = mix, nn.RMSNorm(D), nn.RMSNorm(D)
        s.up, s.down = Lin(D, MLP, False), Lin(MLP, D, False)

    def forward(s, x):
        x = x + s.mix(s.n1(x))
        return x + s.down(F.relu(s.up(s.n2(x))).square())


class Model(nn.Module):
    def __init__(s):
        super().__init__()
        s.emb, s.prior = nn.Embedding(V + 8, D), Lin(V, D, False)
        s.blocks = nn.ModuleList([Block(Attn() if i % 4 == 3 else KDA()) for i in range(16)])
        s.head, s.nf = Lin(D, V, False), nn.RMSNorm(D)

    def forward(s, tok, prior, tgt):
        x = s.emb(tok) + s.prior(prior)
        for b in s.blocks:
            x = b(x)
        lg = 15 * torch.tanh(s.head(s.nf(x)) / 15)
        return F.cross_entropy(lg.view(-1, V), tgt.view(-1))


m = Model()
dt = torch.bfloat16 if a.bf16 else torch.float32
m = m.to(dt)
print("params %d, threads %d, seq %d, qat %s, dtype %s, nokda %s" % (sum(p.numel() for p in m.parameters()), a.threads,
      a.seq, a.qat, dt, a.nokda), flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
tok = torch.randint(0, V, (1, a.seq))
prior = torch.softmax(torch.randn(1, a.seq, V), -1).to(dt)
tgt = torch.randint(0, V, (1, a.seq))
times = []
for i in range(a.steps):
    t = time.perf_counter()
    loss = m(tok, prior, tgt)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    times.append(time.perf_counter() - t)
    print("step %d %.2f s  (%.0f rows/s)" % (i, times[-1], a.seq / times[-1]), flush=True)
t = sorted(times[1:])[len(times[1:]) // 2]
print("RESULT median %.2f s/step, %.0f rows/s, %.2f M rows/h" % (t, a.seq / t, a.seq / t * 3600 / 1e6), flush=True)
t0 = time.perf_counter()
with torch.no_grad():
    for _ in range(2):
        m(tok, prior, tgt)
tf = (time.perf_counter() - t0) / 2
print("FORWARD-ONLY %.2f s, %.0f rows/s" % (tf, a.seq / tf), flush=True)
