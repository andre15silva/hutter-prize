#!/usr/bin/env python3
"""Slot 14, family 2: retrieval as a TRAINED input of the transformer vs post-hoc kNN interpolation (CPU proxy).

Data: a slice of the leader's coder stream (articles zone). Byte-level NoPE transformer with page-reset attention
(the real model reads each article as its own document). Scored in-sample (the real model codes its training data)
on the last `score_bytes` of the slice, so the kNN memory holds the earlier part of the slice.

Stages (each cached in --dir):
  m0     train baseline M0
  st0    M0 states (final normed hidden) + max prob + p(y) for every position
  nb0    SEMCACHE-like neighbours from M0 keys: store where maxp<0.95, look up where maxp<0.99, >=1024 bytes back,
         8 SimHash tables x 14 bits, 24 most recent bucket-mates per table, top 32 by cosine
  ft0    per-position features: "followed" neighbours (lookup at t-1 consistent with byte t -> byte after; lookup at
         t-2 consistent with t-1,t -> byte after), top-8 (byte, weight) + mass.  Available before row t runs.
  m1     train M1 = same model + feature input (embedding += W_f . dist + w . [log1p mass, any]), same seed/schedule
  st1    M1 states / p(y) with ft0 features
  nb1/ft1  self-keyed: neighbours and features from M1's own states (one fixed-point step), M1 rescored with them
  score  arms: A0 = M0; A1 = M0 + post-hoc mix of direct kNN (lookup at t) and followed; B0 = M1 (+input);
         B1 = M1 + same post-hoc mix (neighbours from the arm's keys); B1s = self-keyed variant.
         Post-hoc mix: p = (1-l) p_model(y) + l q(y), l = l0 * M/(M+k); grid over l0, k, tau chosen on the scored
         region for each arm separately (optimistic for every arm alike).

  python -I retr_proxy.py --data censpruef_strom.bin --offset 30000000 --bytes 16000000 --dir OUT
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ANCHOR = bytes.fromhex("20204c2fdf984e0a")
K_NB, TOPF = 32, 8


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
    def __init__(self, L, d, h, m, feat):
        super().__init__()
        self.emb = nn.Embedding(256, d)
        self.feat = feat
        if feat:
            self.wf = nn.Linear(256, d, bias=False)
            self.ws = nn.Linear(2, d, bias=False)
        self.blocks = nn.ModuleList([Block(d, h, m) for _ in range(L)])
        self.nf = nn.RMSNorm(d)
        self.head = nn.Linear(d, 256, bias=False)

    def forward(self, x, mask, fd=None, fs=None, want_h=False):
        h = self.emb(x)
        if self.feat:
            h = h + self.wf(fd) + self.ws(fs)
        for b in self.blocks:
            h = b(h, mask)
        h = self.nf(h)
        return (self.head(h), h) if want_h else self.head(h)


def load(a):
    with open(a.data, 'rb') as f:
        f.seek(a.offset)
        raw = f.read(a.bytes)
    s = np.frombuffer(raw, dtype=np.uint8)
    starts = [0]
    i = raw.find(ANCHOR)
    while i >= 0:
        starts.append(i + len(ANCHOR)); i = raw.find(ANCHOR, i + 1)
    pid = np.zeros(len(raw), dtype=np.int64)
    pid[np.array(starts[1:], dtype=np.int64)] = 1
    return s, np.cumsum(pid)


class Data:
    def __init__(self, a):
        self.a = a
        s, pid = load(a)
        self.s = s
        self.N = len(s)
        self.tr = torch.from_numpy(s.astype(np.int64))
        self.pid = torch.from_numpy(pid)
        self.causal = torch.ones(a.ctx, a.ctx, dtype=torch.bool).tril()

    def mask(self, st):
        p = torch.stack([self.pid[j:j + self.a.ctx] for j in st])
        return ((p[:, :, None] == p[:, None, :]) & self.causal)[:, None]


def feats_dense(ft, st, ctx):
    """ft = (fb [N,8] uint8, fw [N,8] f16, fs [N,2] f32) -> dense (B,T,256), (B,T,2) for windows starting at st"""
    fb, fw, fs = ft
    idx = np.concatenate([np.arange(j, j + ctx) for j in st])
    b = torch.from_numpy(fb[idx].astype(np.int64)).view(len(st), ctx, TOPF)
    w = torch.from_numpy(fw[idx].astype(np.float32)).view(len(st), ctx, TOPF)
    d = torch.zeros(len(st), ctx, 256).scatter_add_(2, b, w)
    return d, torch.from_numpy(fs[idx]).view(len(st), ctx, 2)


def train(a, D, feat, ft, path):
    if os.path.exists(path):
        m = Model(a.L, a.d, a.heads, a.m, feat); m.load_state_dict(torch.load(path)); return m
    torch.manual_seed(a.seed)
    model = Model(a.L, a.d, a.heads, a.m, feat)
    steps = int(a.epochs * (D.N // a.ctx) / a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, steps // 30)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    for s in range(steps):
        st = torch.randint(0, D.N - a.ctx - 1, (a.batch,), generator=g).tolist()
        xb = torch.stack([D.tr[j:j + a.ctx] for j in st]); yb = torch.stack([D.tr[j + 1:j + a.ctx + 1] for j in st])
        fd = fs = None
        if feat:
            fd, fs = feats_dense(ft, st, a.ctx)
        loss = F.cross_entropy(model(xb, D.mask(st), fd, fs).view(-1, 256), yb.view(-1))
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if s % 200 == 0 or s == steps - 1:
            print(f'[{os.path.basename(path)}] step {s}/{steps} bpc {loss.item() / math.log(2):.4f} '
                  f't {time.time() - t0:.0f}s', flush=True)
    torch.save(model.state_dict(), path)
    return model


@torch.no_grad()
def states(a, D, model, ft, path):
    """per position t: key (normed hidden, f16), max prob, p(y=s[t+1]) of the prediction made at row t"""
    if os.path.exists(path):
        z = np.load(path); return z['h'], z['mp'], z['py']
    model.eval()
    N, ctx, half = D.N, a.ctx, a.ctx // 2
    H = np.zeros((N, a.d), dtype=np.float16); mp = np.ones(N, dtype=np.float32); py = np.ones(N, dtype=np.float32)
    sts = list(range(0, N - ctx - 1, half))
    if sts[-1] != N - ctx - 1:
        sts.append(N - ctx - 1)
    t0 = time.time(); filled = 0
    for i in range(0, len(sts), 32):
        st = sts[i:i + 32]
        xb = torch.stack([D.tr[j:j + ctx] for j in st]); yb = torch.stack([D.tr[j + 1:j + ctx + 1] for j in st])
        fd = fs = None
        if model.feat:
            fd, fs = feats_dense(ft, st, ctx)
        lo, h = model(xb, D.mask(st), fd, fs, want_h=True)
        p = F.softmax(lo.float(), -1)
        pmax = p.max(-1).values; pyy = p.gather(-1, yb[..., None])[..., 0]
        for r, j in enumerate(st):
            lo_r = max(filled - j, 0)
            sl = slice(j + lo_r, j + ctx)
            H[sl] = h[r, lo_r:].numpy(); mp[sl] = pmax[r, lo_r:].numpy(); py[sl] = pyy[r, lo_r:].numpy()
            filled = j + ctx
        if i % 3200 == 0:
            print(f'states {i}/{len(sts)} t {time.time() - t0:.0f}s', flush=True)
    np.savez(path, h=H, mp=mp, py=py)
    return H, mp, py


def neighbours(a, H, mp, path):
    if os.path.exists(path):
        z = np.load(path); return z['q'], z['nb'], z['sim']
    N = len(mp)
    keys = torch.from_numpy(H.astype(np.float32))
    keys = keys / keys.norm(dim=1, keepdim=True).clamp_min(1e-6)
    ent = np.flatnonzero((mp < 0.95) & (np.arange(N) < N - 4))
    qry = np.flatnonzero(mp < 0.99)
    g = torch.Generator().manual_seed(1234)
    T, BITS, PER = 8, 14, 24
    tabs = []
    for t in range(T):
        R = torch.randn(a.d, BITS, generator=g)
        code = (((keys @ R) > 0).to(torch.int64) @ (2 ** torch.arange(BITS, dtype=torch.int64))).numpy()
        ek = (code[ent] << 32) | ent
        order = np.argsort(ek)
        tabs.append((code, ek[order], ent[order]))
    print('tables built', flush=True)
    NB = np.full((len(qry), K_NB), -1, dtype=np.int32); SIM = np.zeros((len(qry), K_NB), dtype=np.float16)
    QCH = 500000
    for q0 in range(0, len(qry), QCH):
        qq = qry[q0:q0 + QCH]
        cand = []
        for code, ek, ep in tabs:
            cq = code[qq]
            ins = np.searchsorted(ek, (cq << 32) | np.maximum(qq - 1024, 0), side='right')
            for k in range(1, PER + 1):
                ix = ins - k
                ok = ix >= 0
                ixc = np.where(ok, ix, 0)
                ok &= (ek[ixc] >> 32) == cq
                ok &= ep[ixc] <= qq - 1024
                cand.append(np.where(ok, ep[ixc], -1).astype(np.int32))
        cand = np.stack(cand, 1)
        cand.sort(1)
        dup = np.zeros(cand.shape, dtype=bool); dup[:, 1:] = cand[:, 1:] == cand[:, :-1]
        cand[dup] = -1
        CH = 20000
        for i in range(0, len(qq), CH):
            c = torch.from_numpy(cand[i:i + CH].astype(np.int64))
            valid = c >= 0
            kv = keys[c.clamp_min(0)]
            sim = torch.bmm(kv, keys[torch.from_numpy(qq[i:i + CH])][:, :, None])[..., 0]
            sim[~valid] = -2
            top = sim.topk(K_NB, dim=1)
            nb = c.gather(1, top.indices); nb[top.values < -1] = -1
            NB[q0 + i:q0 + i + CH] = nb.numpy(); SIM[q0 + i:q0 + i + CH] = top.values.clamp_min(-1).numpy()
        print(f'neighbours {q0 + len(qq)}/{len(qry)}', flush=True)
    np.savez(path, q=qry, nb=NB, sim=SIM)
    return qry, NB, SIM


def agg(byts, wts, N_rows):
    """rows of (byte, weight) candidates -> top-8 (byte, weight) + mass, via dense scatter in chunks"""
    fb = np.zeros((N_rows, TOPF), dtype=np.uint8); fw = np.zeros((N_rows, TOPF), dtype=np.float16)
    mass = np.zeros(N_rows, dtype=np.float32)
    CH = 500000
    for i in range(0, N_rows, CH):
        b = torch.from_numpy(byts[i:i + CH].astype(np.int64)); w = torch.from_numpy(wts[i:i + CH])
        dd = torch.zeros(len(b), 256).scatter_add_(1, b, w)
        m = dd.sum(1); top = dd.topk(TOPF, dim=1)
        fb[i:i + CH] = top.indices.numpy(); mass[i:i + CH] = m.numpy()
        fw[i:i + CH] = (top.values / m.clamp_min(1e-9)[:, None]).numpy()
    return fb, fw, mass


def nb_tables(s, qry, NB, SIM, tau):
    """direct (lookup at t predicts s[t+1]) and followed (from t-1, t-2) candidate rows for every position"""
    N = len(s)
    w = np.where(NB >= 0, np.exp((SIM.astype(np.float32) - 1.0) / tau), 0.0).astype(np.float32)
    nbc = np.maximum(NB, 0).astype(np.int64)
    sx = np.concatenate([s, np.zeros(4, np.uint8)])
    # direct at row t=qry
    db = np.zeros((N, K_NB), np.uint8); dw = np.zeros((N, K_NB), np.float32)
    db[qry] = sx[nbc + 1]; dw[qry] = w
    # followed: at row t from lookup at t-1 (consistent: s[n+1]==s[t]) -> s[n+2]; from t-2 -> s[n+3]
    fb = np.zeros((N, 2 * K_NB), np.uint8); fw = np.zeros((N, 2 * K_NB), np.float32)
    t1 = qry + 1; ok = t1 < N; t1 = t1[ok]
    c1 = sx[nbc[ok] + 1] == s[t1][:, None]
    fb[t1, :K_NB] = sx[nbc[ok] + 2]; fw[t1, :K_NB] = np.where(c1, w[ok], 0)
    t2 = qry + 2; ok = t2 < N; t2 = t2[ok]
    c2 = (sx[nbc[ok] + 1] == s[t2 - 1][:, None]) & (sx[nbc[ok] + 2] == s[t2][:, None])
    fb[t2, K_NB:] = sx[nbc[ok] + 3]; fw[t2, K_NB:] = np.where(c2, w[ok], 0)
    return db, dw, fb, fw


def features(s, qry, NB, SIM, tau, path):
    if os.path.exists(path):
        z = np.load(path); return z['fb'], z['fw'], z['fs']
    _, _, fb, fw = nb_tables(s, qry, NB, SIM, tau)
    b, w, m = agg(fb, fw, len(s))
    fs = np.stack([np.log1p(m), (m > 0).astype(np.float32)], 1).astype(np.float32)
    np.savez(path, fb=b, fw=w, fs=fs)
    return b, w, fs


def qy(s, rows_b, rows_w, lo):
    """q(y) and mass for the byte that row t predicts (y = s[t+1]), t >= lo"""
    y = np.concatenate([s[1:], [0]]).astype(np.uint8)[lo:]
    b = rows_b[lo:]; w = rows_w[lo:]
    m = w.sum(1)
    hit = (w * (b == y[:, None])).sum(1)
    return np.where(m > 0, hit / np.maximum(m, 1e-12), 0.0), m


def score(s, py, nbset, lo, label):
    """best post-hoc mix over a grid; nbset = (qry, NB, SIM)"""
    base = -np.log2(np.maximum(py[lo:len(s) - 1], 1e-12)).mean()
    best = (base, None)
    for tau in (0.01, 0.03, 0.1, 0.3):
        db, dw, fb, fw = nb_tables(s, *nbset, tau)
        q, M = qy(s, np.concatenate([db, fb], 1), np.concatenate([dw, fw], 1), lo)
        q, M = q[:-1], M[:-1]; p = py[lo:len(s) - 1]
        for l0 in (0.1, 0.2, 0.35, 0.5, 0.7, 0.9):
            for k in (0.1, 0.5, 2, 8):
                lam = l0 * M / (M + k)
                c = -np.log2(np.maximum((1 - lam) * p + lam * q, 1e-12)).mean()
                if c < best[0]:
                    best = (c, dict(tau=tau, l0=l0, k=k))
    print(f'{label}: model {base:.5f} bpc, + post-hoc kNN {best[0]:.5f} bpc {best[1]}', flush=True)
    return dict(model=float(base), mixed=float(best[0]), grid=best[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--offset', type=int, default=30_000_000)
    ap.add_argument('--bytes', type=int, default=16_000_000)
    ap.add_argument('--score_bytes', type=int, default=4_000_000)
    ap.add_argument('--L', type=int, default=6)
    ap.add_argument('--d', type=int, default=128)
    ap.add_argument('--heads', type=int, default=4)
    ap.add_argument('--m', type=int, default=512)
    ap.add_argument('--ctx', type=int, default=512)
    ap.add_argument('--epochs', type=float, default=3)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--dir', required=True)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    P = lambda n: os.path.join(a.dir, n)
    D = Data(a); s = D.s
    lo = D.N - a.score_bytes
    res = dict(vars(a))
    m0 = train(a, D, False, None, P('m0.pt'))
    H0, mp0, py0 = states(a, D, m0, None, P('st0.npz'))
    nb0 = neighbours(a, H0, mp0, P('nb0.npz'))
    del H0
    print(f'queries {len(nb0[0])} / {D.N}, neighbours found {(nb0[1] >= 0).mean():.3f}', flush=True)
    res['A'] = score(s, py0, nb0, lo, 'A  (M0)')
    ft0 = features(s, *nb0, a.tau, P('ft0.npz'))
    m1 = train(a, D, True, ft0, P('m1.pt'))
    H1, mp1, py1 = states(a, D, m1, ft0, P('st1.npz'))
    res['B_m0keys'] = score(s, py1, nb0, lo, 'B  (M1, M0 keys)')
    nb1 = neighbours(a, H1, mp1, P('nb1.npz'))
    del H1
    ft1 = features(s, *nb1, a.tau, P('ft1.npz'))
    _, _, py1s = states(a, D, m1, ft1, P('st1s.npz'))
    res['B_self'] = score(s, py1s, nb1, lo, 'Bs (M1, own keys, one refresh)')
    json.dump(res, open(P('result.json'), 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('A', 'B_m0keys', 'B_self')}))


if __name__ == '__main__':
    main()
