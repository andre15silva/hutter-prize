#!/usr/bin/env python3
"""Slot 18 attempt 3: does retraining remove the context damage of eliding confident rows? CPU proxy.
Small causal transformer on the c40 coder stream with the PPMd prior added at the output (as the leader's head does).
A row j feeds token t_j (+ embedding of t_{j-1}) and predicts t_{j+1}. Rule: row j is elided when the PPMd prior of
its target t_{j+1} has max >= THR (decoder-computable before coding t_{j+1}).
  arm A: all rows fed, trained on all targets.        arm B: elided rows removed from the sequence, trained on the rest.
Eval on held-out tail, bits per unflagged target: A on full rows (base), B on gapped rows (retrained damage),
A on gapped rows (zero-shot damage).   gap_proxy.py <pkgdir> <arm A|B> <out.pt> [thr] [steps]   then  --eval A.pt B.pt
"""
import math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
P = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/neif2-c40"
V, D, L, H, CTX, BS = 208, 192, 4, 3, 512, 16
NTRAIN = 22_000_000

def load(pkg, thr):
    tok = np.fromfile(os.path.join(pkg, "pkg/ppmd-bytes.uint8"), dtype=np.uint8)
    pri = np.memmap(os.path.join(pkg, "priors/ppmd-probs.float16"), dtype=np.float16, mode="r").reshape(-1, V)
    n = len(tok)
    cache = os.path.join(os.environ.get("TMPDIR", "/tmp"), "pmax.npy")
    if os.path.exists(cache):
        pmax = np.load(cache)
    else:
        pmax = np.empty(n, np.float32)
        for a in range(0, n, 1 << 20):
            pmax[a:a + (1 << 20)] = pri[a:a + (1 << 20)].astype(np.float32).max(1)
        np.save(cache, pmax)
    # row j (feeds tok[j]) predicts tok[j+1] with prior row pri[j] (row t-1 = distribution of token t)
    flag = pmax[:-1] >= thr          # flag[j]: row j elidable
    return tok, pri, flag

class Blk(nn.Module):
    def __init__(s):
        super().__init__(); s.n1 = nn.LayerNorm(D); s.att = nn.Linear(D, 3 * D); s.o = nn.Linear(D, D)
        s.n2 = nn.LayerNorm(D); s.f1 = nn.Linear(D, 4 * D); s.f2 = nn.Linear(4 * D, D)
    def forward(s, x):
        B, T, _ = x.shape
        q, k, v = s.att(s.n1(x)).view(B, T, 3, H, D // H).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + s.o(y)
        return x + s.f2(F.relu(s.f1(s.n2(x))).square())

class M(nn.Module):
    def __init__(s):
        super().__init__(); s.e = nn.Embedding(V, D); s.e1 = nn.Embedding(V, D); s.pos = nn.Embedding(CTX, D)
        s.b = nn.ModuleList(Blk() for _ in range(L)); s.n = nn.LayerNorm(D); s.h = nn.Linear(D, V)
    def forward(s, t, t1, lp):
        x = s.e(t) + s.e1(t1) + s.pos.weight[: t.shape[1]]
        for b in s.b: x = b(x)
        return s.h(s.n(x)) + lp        # prior logit mixing

def batch(rows, tok, pri, starts, flag_all=None):
    # rows: index array of fed rows (sorted); a sequence = CTX consecutive fed rows
    idx = np.stack([rows[s:s + CTX] for s in starts])
    t = torch.from_numpy(tok[idx].astype(np.int64)); t1 = torch.from_numpy(tok[np.maximum(idx - 1, 0)].astype(np.int64))
    y = torch.from_numpy(tok[idx + 1].astype(np.int64))
    lp = torch.from_numpy(np.log(np.maximum(pri[idx.ravel()].astype(np.float32), 1e-6))).view(len(starts), CTX, V)
    return t, t1, y, lp, idx

def train(arm, out, thr, steps):
    tok, pri, flag = load(P, thr)
    rows = np.arange(NTRAIN - 1)
    if arm == "B": rows = rows[~flag[: NTRAIN - 1]]
    SEED = int(os.environ.get("SEED", "1")); torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    m = M(); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.98))
    t0 = time.time()
    for it in range(steps):
        lr = 1e-3 * min(1, (it + 1) / 200) * (0.5 * (1 + math.cos(math.pi * it / steps)) * 0.95 + 0.05)
        for g in opt.param_groups: g["lr"] = lr
        t, t1, y, lp, _ = batch(rows, tok, pri, rng.integers(0, len(rows) - CTX, BS))
        loss = F.cross_entropy(m(t, t1, lp).view(-1, V), y.view(-1))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 200 == 0 or it == steps - 1:
            print("arm %s it %d loss %.4f bits %.4f lr %.2e %.0fs" % (arm, it, loss.item(), loss.item() / math.log(2), lr, time.time() - t0), flush=True)
    torch.save(m.state_dict(), out)

@torch.no_grad()
def evaluate(pa, pb, thr):
    tok, pri, flag = load(P, thr)
    n = len(tok) - 1
    ev = np.arange(NTRAIN, n - 1)
    res = {}
    for name, path, gapped in (("A_full", pa, False), ("B_gapped", pb, True), ("A_gapped", pa, True)):
        m = M(); m.load_state_dict(torch.load(path)); m.eval()
        rows = ev[~flag[ev]] if gapped else ev
        bits = 0.0; cnt = 0; bitsF = 0.0; cntF = 0; pri_bits = 0.0
        # non-overlapping windows; score only the second half of each window (>= CTX/2 rows of context)
        st = list(range(0, len(rows) - CTX, CTX // 2))
        for g in range(0, len(st), 32):
            t, t1, y, lp, idx = batch(rows, tok, pri, st[g:g + 32])
            lg = F.log_softmax(m(t, t1, lp), -1)[:, CTX // 2:]
            yy = y[:, CTX // 2:]; ii = idx[:, CTX // 2:]
            b = (-lg.gather(2, yy[..., None])[..., 0].numpy() / math.log(2)).ravel()
            u = ~flag[ii.ravel()]
            bits += b[u].sum(); cnt += int(u.sum()); bitsF += b[~u].sum(); cntF += int((~u).sum())
        res[name] = (bits / cnt, cnt, bitsF / max(cntF, 1), cntF)
        print("EVAL %-9s unflagged bits/row %.5f (n=%d)  flagged %.5f (n=%d)" % (name, bits / cnt, cnt, bitsF / max(cntF, 1), cntF), flush=True)
    b0 = res["A_full"][0]
    print("RESULT thr=%g flagged_share=%.4f base %.5f retrained_damage %+.5f zeroshot_damage %+.5f ratio %.3f" % (
        thr, flag[ev].mean(), b0, res["B_gapped"][0] - b0, res["A_gapped"][0] - b0,
        (res["B_gapped"][0] - b0) / max(1e-9, res["A_gapped"][0] - b0)), flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "--eval":
        evaluate(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.99)
    else:
        train(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.99, int(sys.argv[4]) if len(sys.argv) > 4 else 3000)
