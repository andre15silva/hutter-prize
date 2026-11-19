#!/usr/bin/env python3
"""Slot 10, family "cross-document context": does a model TRAINED to see the previous page (no reset at page anchors,
in the leader's similarity order) beat one trained with a reset at every page?  (Slot 03 measured only the shipped
model fed a tail it was not trained for: worse.)

Data: a slice of the leader's coder stream (articles zone), pages split at the page anchor.  Byte-level pre-norm
transformer without positional embeddings (NoPE, so both arms see positions the same way), window ctx.
  arm reset: attention block-diagonal by page (a page never sees the one before it)
  arm carry: plain causal attention across pages
Scored in-sample (the real model codes its training data) on the second half of each window, broken down by the
position of the byte inside its page (only bytes closer than ctx to their page start can differ).

  python -I xdoc_proxy.py --arm reset --data censpruef_strom.bin --offset 30000000 --bytes 8000000 --out r.json
"""
import argparse, json, math, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ANCHOR = bytes.fromhex("20204c2fdf984e0a")


class Block(nn.Module):
    def __init__(self, d, h, m):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.up = nn.Linear(d, m, bias=False)
        self.down = nn.Linear(m, d, bias=False)

    def forward(self, x, mask):
        B, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, d))
        return x + self.down(F.relu(self.up(self.n2(x))).square())


class Model(nn.Module):
    def __init__(self, L, d, h, m):
        super().__init__()
        self.emb = nn.Embedding(256, d)
        self.blocks = nn.ModuleList([Block(d, h, m) for _ in range(L)])
        self.nf = nn.RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)

    def forward(self, x, mask):
        h = self.emb(x)
        for b in self.blocks:
            h = b(h, mask)
        return self.head(self.nf(h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('reset', 'carry'), required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--offset', type=int, default=30_000_000)
    ap.add_argument('--bytes', type=int, default=8_000_000)
    ap.add_argument('--L', type=int, default=6)
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--m', type=int, default=512)
    ap.add_argument('--ctx', type=int, default=512)
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--score_bytes', type=int, default=2_000_000)
    ap.add_argument('--max_steps', type=int, default=0)
    ap.add_argument('--shuffle_pages', type=int, default=0, help='seed>0: random page order (control for relatedness)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    with open(a.data, 'rb') as f:
        f.seek(a.offset)
        raw = f.read(a.bytes)
    if a.shuffle_pages:
        parts = raw.split(ANCHOR)
        head, body = parts[0], parts[1:-1]      # keep the first and last fragments in place
        rng = np.random.default_rng(a.shuffle_pages); rng.shuffle(body)
        raw = ANCHOR.join([head] + body + [parts[-1]])
    tr = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).astype(np.int64))
    # page id per byte (a page starts behind an anchor) and position inside the page
    starts = [0]
    i = raw.find(ANCHOR)
    while i >= 0:
        starts.append(i + len(ANCHOR)); i = raw.find(ANCHOR, i + 1)
    pid = np.zeros(len(raw), dtype=np.int64)
    pid[np.array(starts[1:], dtype=np.int64)] = 1
    pid = np.cumsum(pid)
    pos_in_page = np.arange(len(raw)) - np.array(starts, dtype=np.int64)[pid]
    pid_t = torch.from_numpy(pid)
    causal = torch.ones(a.ctx, a.ctx, dtype=torch.bool).tril()

    def mask_for(st):
        if a.arm == 'carry':
            return causal
        p = torch.stack([pid_t[s:s + a.ctx] for s in st])                 # B x T
        same = p[:, :, None] == p[:, None, :]
        return (same & causal)[:, None]                                   # B x 1 x T x T

    model = Model(a.L, a.d, a.heads, a.m)
    steps = int(a.epochs * (len(tr) // a.ctx) / a.batch)
    if a.max_steps: steps = min(steps, a.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    for s in range(steps):
        st = torch.randint(0, len(tr) - a.ctx - 1, (a.batch,), generator=g).tolist()
        xb = torch.stack([tr[j:j + a.ctx] for j in st]); yb = torch.stack([tr[j + 1:j + a.ctx + 1] for j in st])
        loss = F.cross_entropy(model(xb, mask_for(st)).view(-1, 256), yb.view(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if s % 200 == 0 or s == steps - 1:
            print(f'step {s}/{steps} bpc {loss.item() / math.log(2):.4f} t {time.time() - t0:.0f}s', flush=True)

    # in-sample score, second half of windows with stride ctx/2; target byte j+1 is predicted at row j
    model.eval()
    half = a.ctx // 2
    edges = [0, 64, 128, 256, a.ctx, 10 ** 12]
    tot = np.zeros(len(edges) - 1); cnt = np.zeros(len(edges) - 1)
    n = min(len(tr), a.score_bytes)
    sts = list(range(0, n - a.ctx - 1, half))
    with torch.no_grad():
        for i in range(0, len(sts), 32):
            st = sts[i:i + 32]
            xb = torch.stack([tr[j:j + a.ctx] for j in st]); yb = torch.stack([tr[j + 1:j + a.ctx + 1] for j in st])
            lp = F.cross_entropy(model(xb, mask_for(st))[:, half:].reshape(-1, 256), yb[:, half:].reshape(-1),
                                 reduction='none').view(len(st), -1).numpy() / math.log(2)
            tpos = np.stack([pos_in_page[j + 1 + half:j + 1 + a.ctx] for j in st])
            b = np.searchsorted(edges, tpos, side='right') - 1
            for k in range(len(edges) - 1):
                sel = b == k
                tot[k] += lp[sel].sum(); cnt[k] += sel.sum()
    res = dict(vars(a)); res.update(pages=len(starts), steps=steps, train_s=time.time() - t0,
                                    bpc=float(tot.sum() / cnt.sum()),
                                    by_pos={f'{edges[k]}-{edges[k + 1]}': [float(tot[k] / max(cnt[k], 1)), int(cnt[k])]
                                            for k in range(len(edges) - 1)})
    print(json.dumps({k: v for k, v in res.items() if k in ('arm', 'pages', 'bpc', 'by_pos', 'train_s')}))
    json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
