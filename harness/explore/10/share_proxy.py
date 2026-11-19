#!/usr/bin/env python3
"""Slot 10, family B: decouple shipped bytes from FLOPs.

CPU proxy.  Small byte-level transformers trained on a slice of enwik9 and scored on the same slice
(the real model is scored on the data it was trained on).  Arms at equal FLOPs per token unless noted:

  A    L layers, untied                                   (reference: bytes N, FLOPs F)
  B    L/2 layers, untied                                 (bytes ~N/2, FLOPs F/2): the param-scaling curve
  C    L layers, weights shared in a cycle of L/2 blocks  (bytes ~N/2, FLOPs F)
  D    as C plus per-layer rank-r LoRA on every matrix    (bytes ~N/2 + small, FLOPs ~F)
  E    L layers, untied, MLP-up of every layer frozen PRNG (bytes N - L*d*m, FLOPs F)

Decision quantity: effective parameter count of C/D/E on the A-B loss curve
(log-linear interpolation in unique params), i.e. N_eff / N_unique.

  python -I share_proxy.py --arm A --data enwik9 --offset 300000000 --bytes 8000000 --out res.json
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Lin(nn.Module):
    """Linear (no bias) with optional frozen PRNG base and optional LoRA delta owned by the *caller*."""

    def __init__(self, din, dout, frozen_seed=None):
        super().__init__()
        w = torch.empty(dout, din)
        if frozen_seed is not None:
            g = torch.Generator().manual_seed(frozen_seed)
            w.normal_(0, 1.0 / math.sqrt(din), generator=g)
            self.register_buffer('w', w)
            self.trainable = False
        else:
            nn.init.normal_(w, 0, 1.0 / math.sqrt(din))
            self.w = nn.Parameter(w)
            self.trainable = True

    def forward(self, x, lora=None):
        y = F.linear(x, self.w)
        if lora is not None:
            a, b = lora
            y = y + F.linear(F.linear(x, a), b)
        return y


class Block(nn.Module):
    def __init__(self, d, h, m, frozen_up_seed=None):
        super().__init__()
        self.h = h
        self.qkv = Lin(d, 3 * d)
        self.o = Lin(d, d)
        self.up = Lin(d, m, frozen_seed=frozen_up_seed)
        self.down = Lin(m, d)

    def forward(self, x, n1, n2, lora=None):
        B, T, d = x.shape
        lo = lora or {}
        q, k, v = self.qkv(n1(x), lo.get('qkv')).split(d, dim=-1)
        q = q.view(B, T, self.h, -1).transpose(1, 2)
        k = k.view(B, T, self.h, -1).transpose(1, 2)
        v = v.view(B, T, self.h, -1).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, d), lo.get('o'))
        u = F.relu(self.up(n2(x), lo.get('up'))).square()
        return x + self.down(u, lo.get('down'))


class Model(nn.Module):
    def __init__(self, arm, L, d, h, m, ctx, rank):
        super().__init__()
        self.arm, self.L = arm, L
        nl = L // 2 if arm == 'B' else L
        nb = L // 2 if arm in ('C', 'D') else nl
        self.order = [i % nb for i in range(nl)]          # cycle sharing for C/D, identity otherwise
        self.blocks = nn.ModuleList(
            [Block(d, h, m, frozen_up_seed=(1000 + i) if arm == 'E' else None) for i in range(nb)])
        self.n1 = nn.ModuleList([nn.RMSNorm(d) for _ in range(nl)])   # per-layer norms always untied (cheap)
        self.n2 = nn.ModuleList([nn.RMSNorm(d) for _ in range(nl)])
        self.emb = nn.Embedding(256, d)
        self.pos = nn.Parameter(torch.zeros(ctx, d))
        self.nf = nn.RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)
        self.loras = None
        if arm == 'D':
            shapes = {'qkv': (d, 3 * d), 'o': (d, d), 'up': (d, m), 'down': (m, d)}
            self.loras = nn.ModuleList()
            for _ in range(nl):
                pl = nn.ParameterDict()
                for k, (din, dout) in shapes.items():
                    pl[k + '_a'] = nn.Parameter(torch.randn(rank, din) / math.sqrt(din))
                    pl[k + '_b'] = nn.Parameter(torch.zeros(dout, rank))
                self.loras.append(pl)

    def forward(self, x):
        T = x.shape[1]
        h = self.emb(x) + self.pos[:T]
        for li, bi in enumerate(self.order):
            lora = None
            if self.loras is not None:
                p = self.loras[li]
                lora = {k: (p[k + '_a'], p[k + '_b']) for k in ('qkv', 'o', 'up', 'down')}
            h = self.blocks[bi](h, self.n1[li], self.n2[li], lora)
        return self.head(self.nf(h))

    def shipped_params(self):
        """Parameters that would have to ship (trainable, counted once even if reused)."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--offset', type=int, default=300_000_000)
    ap.add_argument('--bytes', type=int, default=8_000_000)
    ap.add_argument('--heldout', type=int, default=1_000_000)
    ap.add_argument('--L', type=int, default=8)
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--m', type=int, default=512)
    ap.add_argument('--ctx', type=int, default=256)
    ap.add_argument('--rank', type=int, default=8)
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max_steps', type=int, default=0, help='smoke test')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    with open(a.data, 'rb') as f:
        f.seek(a.offset)
        raw = np.frombuffer(f.read(a.bytes + a.heldout), dtype=np.uint8)
    tr = torch.from_numpy(raw[:a.bytes].astype(np.int64))
    ho = torch.from_numpy(raw[a.bytes:].astype(np.int64))
    model = Model(a.arm, a.L, a.d, a.heads, a.m, a.ctx, a.rank)
    nparam = model.shipped_params()
    nseq = len(tr) // a.ctx
    steps = int(a.epochs * nseq / a.batch)
    if a.max_steps: steps = min(steps, a.max_steps)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, betas=(0.9, 0.95),
                            weight_decay=0.0)
    warm = max(1, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    log = []
    for s in range(steps):
        starts = torch.randint(0, len(tr) - a.ctx - 1, (a.batch,), generator=g)
        xb = torch.stack([tr[i:i + a.ctx] for i in starts])
        yb = torch.stack([tr[i + 1:i + a.ctx + 1] for i in starts])
        loss = F.cross_entropy(model(xb).view(-1, 256), yb.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if s % 200 == 0 or s == steps - 1:
            log.append((s, loss.item() / math.log(2), time.time() - t0))
            print(f'step {s}/{steps} bpc {loss.item() / math.log(2):.4f} t {time.time() - t0:.0f}s', flush=True)

    @torch.no_grad()
    def score(seq, limit):
        """bits/byte over non-overlapping windows, scoring the second half of each window
        (each byte sees >= ctx/2 bytes of context), stride ctx/2."""
        model.eval()
        half = a.ctx // 2
        n = min(len(seq), limit)
        tot, cnt = 0.0, 0
        starts = list(range(0, n - a.ctx - 1, half))
        for i in range(0, len(starts), 64):
            ss = starts[i:i + 64]
            xb = torch.stack([seq[j:j + a.ctx] for j in ss])
            yb = torch.stack([seq[j + 1:j + a.ctx + 1] for j in ss])
            lp = F.cross_entropy(model(xb)[:, half:].reshape(-1, 256), yb[:, half:].reshape(-1), reduction='sum')
            tot += lp.item(); cnt += yb[:, half:].numel()
        return tot / cnt / math.log(2)

    res = dict(vars(a))
    res.update(shipped_params=nparam, steps=steps, train_seconds=time.time() - t0,
               bpc_train=score(tr, 2_000_000), bpc_heldout=score(ho, a.heldout), log=log,
               threads=torch.get_num_threads())
    print(json.dumps({k: v for k, v in res.items() if k != 'log'}))
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
