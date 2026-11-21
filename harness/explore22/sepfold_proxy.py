"""Slot 22 sepfold: CPU proxy for the bits side of separator elision.
Two arms on the same slice of the real coder stream (token ids of ppmd-bytes.uint8):
  orig   : the stream as is
  fold   : every space directly before a word start (code lead byte, or case mark 0x40/0x07 + code) removed;
           a glue token (id 208) inserted before every word start that had no space. Exactly invertible (checked).
A small causal transformer is trained in-sample (fixed number of epochs over each arm's rows) and the total bits of
the whole slice are compared (sliding chunks, every row scored once with >= CTX/8 rows of context), plus a held-out
slice. Output: total bits per arm; the comparison is total bits (rows differ between arms)."""
import argparse, math, time, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument('--stream', required=True); ap.add_argument('--bitmap', required=True)
ap.add_argument('--arm', choices=['orig', 'fold'], required=True)
ap.add_argument('--start', type=int, default=20_000_000); ap.add_argument('--n', type=int, default=8_000_000)
ap.add_argument('--nheld', type=int, default=1_000_000)
ap.add_argument('--epochs', type=float, default=10); ap.add_argument('--ctx', type=int, default=512)
ap.add_argument('--d', type=int, default=128); ap.add_argument('--layers', type=int, default=4)
ap.add_argument('--bs', type=int, default=32); ap.add_argument('--lr', type=float, default=2e-3)
ap.add_argument('--seed', type=int, default=1); ap.add_argument('--threads', type=int, default=16)
ap.add_argument('--out', required=True)
a = ap.parse_args()
torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
GLUE = 208

tok_all = np.fromfile(a.stream, np.uint8)
bm = np.unpackbits(np.fromfile(a.bitmap, np.uint8), bitorder='little').astype(bool)
used = np.nonzero(bm)[0]; assert len(used) == 208
lut = np.zeros(256, np.uint8); lut[:208] = used
inv = np.zeros(256, np.int16) - 1; inv[used] = np.arange(208)
SP = int(inv[0x20])


def word_starts(b):
    """b: raw byte values; returns bool mask of word-start rows"""
    n = len(b); role = np.zeros(n, np.int8); bl = b.tolist(); i = 0
    while i < n:
        x = bl[i]
        if x == 0x0C:
            role[i] = 4
            if i + 1 < n: role[i + 1] = 4
            i += 2; continue
        if x >= 0x80:
            role[i] = 1; i += 1 if x < 0xD0 else (2 if (i + 1 >= n or bl[i + 1] < 0xD0) else 3); continue
        i += 1
    nxt = np.zeros(n, bool); nxt[:-1] = role[1:] == 1
    cm = np.isin(b, [0x40, 0x07]) & nxt & (role == 0)
    prev_cm = np.concatenate([[False], cm[:-1]])
    return cm | ((role == 1) & ~prev_cm)


def fold(t):
    b = lut[t]; ws = word_starts(b)
    prev_sp = np.concatenate([[False], t[:-1] == SP])
    drop = np.zeros(len(t), bool); drop[:-1] = ws[1:] & prev_sp[1:]       # the space rows
    glue_before = ws & ~prev_sp
    out = []
    t16 = t.astype(np.int16)
    # build: for each row i not dropped: if glue_before[i], emit GLUE then t[i]
    keep = ~drop
    reps = keep.astype(np.int64) + (glue_before & keep).astype(np.int64)
    res = np.empty(int(reps.sum()), np.int16)
    idx = np.cumsum(reps) - reps          # start index of row i in output
    g = glue_before & keep
    res[idx[g]] = GLUE
    res[(idx + g.astype(np.int64))[keep]] = t16[keep]
    return res, ws


def unfold(f):
    """inverse: GLUE before a word start -> nothing; a word start without GLUE before it -> insert a space"""
    fb = np.where(f == GLUE, 0, lut[np.clip(f, 0, 207)]).astype(np.uint8)
    # word starts are determined on the folded stream without the glue tokens
    nog = f[f != GLUE]
    gl_before = np.zeros(len(nog), bool)
    gpos = np.nonzero(f == GLUE)[0]
    # index in nog of the row following each glue
    k = gpos - np.arange(len(gpos))
    gl_before[k] = True
    ws = word_starts(lut[nog])
    ins = ws & ~gl_before
    out = np.empty(len(nog) + int(ins.sum()), np.int16)
    reps = 1 + ins.astype(np.int64); idx = np.cumsum(reps) - reps
    out[idx[ins]] = SP
    out[(idx + ins)] = nog
    return out


def arm_stream(t):
    if a.arm == 'orig':
        return t.astype(np.int16)
    f, _ = fold(t)
    u = unfold(f)
    assert len(u) == len(t) and (u == t).all(), 'fold is not invertible on this slice'
    return f


tr = tok_all[a.start:a.start + a.n]
he = tok_all[a.start + a.n:a.start + a.n + a.nheld]
S_tr = torch.from_numpy(arm_stream(tr).astype(np.int64))
S_he = torch.from_numpy(arm_stream(he).astype(np.int64))
print(f'arm {a.arm}: train rows {len(S_tr):,} (orig {len(tr):,}, {len(S_tr)/len(tr)-1:+.2%}), held rows {len(S_he):,}', flush=True)
V = 209


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.ln1 = nn.LayerNorm(d); s.qkv = nn.Linear(d, 3 * d, bias=False); s.o = nn.Linear(d, d, bias=False)
        s.ln2 = nn.LayerNorm(d); s.up = nn.Linear(d, 4 * d, bias=False); s.dn = nn.Linear(4 * d, d, bias=False)

    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + s.o(y)
        return x + s.dn(F.relu(s.up(s.ln2(x))).square())


class LM(nn.Module):
    def __init__(s, d, L, ctx):
        super().__init__()
        s.emb = nn.Embedding(V, d); s.pos = nn.Embedding(ctx, d)
        s.blocks = nn.ModuleList([Block(d, 4) for _ in range(L)]); s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, V, bias=False)

    def forward(s, x):
        h = s.emb(x) + s.pos(torch.arange(x.shape[1]))
        for b in s.blocks: h = b(h)
        return s.head(s.ln(h))


m = LM(a.d, a.layers, a.ctx)
print('params', sum(p.numel() for p in m.parameters()), flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
N = len(S_tr); C = a.ctx
steps = int(a.epochs * N / (a.bs * C))
warm = 100
t0 = time.time()
for st in range(steps):
    lr = a.lr * min(1, (st + 1) / warm) * 0.5 * (1 + math.cos(math.pi * st / steps))
    for g in opt.param_groups: g['lr'] = lr
    ix = torch.randint(0, N - C - 1, (a.bs,))
    xb = torch.stack([S_tr[i:i + C] for i in ix]); yb = torch.stack([S_tr[i + 1:i + C + 1] for i in ix])
    loss = F.cross_entropy(m(xb).view(-1, V), yb.view(-1))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    if st % 200 == 0 or st == steps - 1:
        print(f'step {st}/{steps} loss {loss.item()/math.log(2):.4f} b/row lr {lr:.2e} {time.time()-t0:.0f}s', flush=True)


@torch.no_grad()
def total_bits(S):
    m.eval(); n = len(S); W = C // 8; stride = C - W; tot = 0.0; cnt = 0
    starts = list(range(0, n - 1, stride))
    for j in range(0, len(starts), 64):
        xs, ys, ms = [], [], []
        for s0 in starts[j:j + 64]:
            e = min(s0 + C, n - 1)
            x = torch.zeros(C, dtype=torch.long); y = torch.zeros(C, dtype=torch.long); mk = torch.zeros(C, dtype=torch.bool)
            L = e - s0; x[:L] = S[s0:e]; y[:L] = S[s0 + 1:e + 1]
            lo_ = 0 if s0 == 0 else W
            mk[lo_:L] = True
            xs.append(x); ys.append(y); ms.append(mk)
        x = torch.stack(xs); y = torch.stack(ys); mk = torch.stack(ms)
        lp = F.cross_entropy(m(x).view(-1, V), y.view(-1), reduction='none').view(x.shape)
        tot += lp[mk].sum().item() / math.log(2); cnt += int(mk.sum())
    m.train(); return tot, cnt


tb, tc = total_bits(S_tr); hb, hc = total_bits(S_he)
res = dict(arm=a.arm, seed=a.seed, rows_train=len(S_tr), rows_orig=len(tr), train_bits=tb, train_scored=tc,
           train_bytes=tb / 8, held_bits=hb, held_scored=hc, held_bytes=hb / 8, steps=steps, secs=time.time() - t0,
           args=vars(a))
print(json.dumps(res), flush=True)
json.dump(res, open(a.out, 'w'))
