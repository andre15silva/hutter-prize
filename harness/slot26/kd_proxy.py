#!/usr/bin/env python3
"""Slot 26 CPU proxy: does distillation from an unshipped teacher lower a capacity-limited student's code length on
its OWN training data (train set = test set, as in the Hutter setting)?

Byte-level pre-norm transformer (ReLU^2 MLP, RMSNorm, learned positions, no biases). Data = a fixed slice of enwik9 cut
into fixed non-overlapping windows of ctx bytes; every window is both training data and scored data (in-sample CE in
bits/byte over every position of every window). A teacher's top-K log-probs for every position of every window are
cached once (mode cache), so the KD arms cost the same per step as the hard-label arms.

Modes
  train   train a model (from scratch or --init), optionally with fake int-k weights (--qbits, per-row absmax, STE) and
          a KD target (--teacher cache, --alpha).  loss = (1-alpha) CE(hard) + alpha CE(teacher_topK+rest || student)
  cache   load a checkpoint and write top-K log-probs for all windows
  score   score a checkpoint (fp and, with --qbits, quantised)
"""
import argparse, json, math, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LN2 = math.log(2)


def fq(w, qbits):
    """fake symmetric per-row quantisation with absmax scale, straight-through estimator"""
    if not qbits:
        return w
    qmax = 2 ** (qbits - 1) - 1
    s = w.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / qmax
    q = torch.clamp(torch.round(w / s), -qmax, qmax) * s
    return w + (q - w).detach()


class QLinear(nn.Linear):
    qbits = 0

    def forward(self, x):
        return F.linear(x, fq(self.weight, QLinear.qbits))


class Block(nn.Module):
    def __init__(self, d, h, m):
        super().__init__()
        self.h = h
        self.qkv = QLinear(d, 3 * d, bias=False)
        self.o = QLinear(d, d, bias=False)
        self.up = QLinear(d, m, bias=False)
        self.down = QLinear(m, d, bias=False)
        for w in (self.qkv.weight, self.up.weight):
            nn.init.normal_(w, 0, 1 / math.sqrt(d))
        nn.init.normal_(self.o.weight, 0, 0.5 / math.sqrt(d))
        nn.init.normal_(self.down.weight, 0, 0.5 / math.sqrt(m))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(F.rms_norm(x, (d,))).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, d))
        return x + self.down(F.relu(self.up(F.rms_norm(x, (d,)))).square())


class Net(nn.Module):
    def __init__(self, L, d, h, m, ctx):
        super().__init__()
        self.emb = nn.Embedding(256, d)
        nn.init.normal_(self.emb.weight, 0, 1.0)
        self.pos = nn.Parameter(torch.zeros(ctx, d))
        self.blocks = nn.ModuleList([Block(d, h, m) for _ in range(L)])
        self.head = QLinear(d, 256, bias=False)
        nn.init.normal_(self.head.weight, 0, 1 / math.sqrt(d))

    def forward(self, x):
        T = x.shape[1]
        e = fq(self.emb.weight, QLinear.qbits)[x]
        h = F.rms_norm(e, (e.shape[-1],)) + self.pos[:T]
        for b in self.blocks:
            h = b(h)
        return self.head(F.rms_norm(h, (h.shape[-1],)))


def load_windows(path, offset, nbytes, ctx):
    n = nbytes // (ctx + 1)
    with open(path, "rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(n * (ctx + 1)), dtype=np.uint8)
    # window i = bytes [i*(ctx+1), (i+1)*(ctx+1)): inputs first ctx, targets last ctx (every byte of the slice is a
    # target exactly once except the first byte of each window)
    return torch.from_numpy(raw.reshape(n, ctx + 1).astype(np.int64))


def kd_ce(logits, tlp, tidx):
    """cross-entropy of the teacher's top-K(+rest bucket) distribution against the student, nats per position"""
    ls = logits.log_softmax(-1)
    s_top = ls.gather(-1, tidx)
    pt = tlp.exp()
    rest = (1 - pt.sum(-1)).clamp_min(1e-9)
    masked = ls.scatter(-1, tidx, float("-inf"))
    s_rest = torch.logsumexp(masked, -1)
    return -((pt * s_top).sum(-1) + rest * s_rest).mean()


@torch.no_grad()
def score(model, W, bs=128):
    model.eval()
    tot = 0.0
    for i in range(0, len(W), bs):
        w = W[i:i + bs]
        tot += F.cross_entropy(model(w[:, :-1]).reshape(-1, 256), w[:, 1:].reshape(-1), reduction="sum").item()
    model.train()
    return tot / (W.shape[0] * (W.shape[1] - 1)) / LN2


def build(a):
    return Net(a.L, a.d, a.heads, a.m, a.ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["train", "cache", "score"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--offset", type=int, default=300_000_000)
    ap.add_argument("--bytes", type=int, default=12_000_000)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--L", type=int, default=4)
    ap.add_argument("--d", type=int, default=80)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--m", type=int, default=320)
    ap.add_argument("--qbits", type=int, default=0)
    ap.add_argument("--init", default="")
    ap.add_argument("--init2", default="", help="cache mode: second checkpoint (same shape); teacher = mean of probs")
    ap.add_argument("--L2", type=int, default=0, help="cache mode: shape of --init2 if different (0 = same)")
    ap.add_argument("--d2", type=int, default=0)
    ap.add_argument("--m2", type=int, default=0)
    ap.add_argument("--teacher", default="", help="cache prefix (writes/reads <prefix>.lp.npy, <prefix>.idx.npy)")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--K", type=int, default=32)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--sched", default="scratch", help="scratch | rewarm:r0,warmfrac,final")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--save", default="")
    ap.add_argument("--score_every", type=float, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    W = load_windows(a.data, a.offset, a.bytes, a.ctx)
    model = build(a)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True), strict=True)
    res = dict(vars(a), windows=len(W), params=sum(p.numel() for p in model.parameters()),
               threads=torch.get_num_threads())
    t0 = time.time()

    if a.mode == "cache":
        model.eval()
        m2 = None
        if a.init2:
            import copy
            b = copy.copy(a)
            if a.L2: b.L, b.d, b.m = a.L2, a.d2, a.m2
            m2 = build(b)
            m2.load_state_dict(torch.load(a.init2, map_location="cpu", weights_only=True), strict=True)
            m2.eval()
        n, T = len(W), a.ctx
        lp = np.lib.format.open_memmap(a.teacher + ".lp.npy", "w+", np.float16, (n, T, a.K))
        ix = np.lib.format.open_memmap(a.teacher + ".idx.npy", "w+", np.uint8, (n, T, a.K))
        tot = 0.0
        with torch.no_grad():
            for i in range(0, n, 128):
                w = W[i:i + 128]
                ls = model(w[:, :-1]).log_softmax(-1)
                if m2 is not None:
                    ls = torch.logaddexp(ls, m2(w[:, :-1]).log_softmax(-1)) - LN2
                tot -= ls.gather(-1, w[:, 1:].unsqueeze(-1)).sum().item()
                v, j = ls.topk(a.K, -1)
                lp[i:i + 128] = v.half().numpy()
                ix[i:i + 128] = j.to(torch.uint8).numpy()
        lp.flush(); ix.flush()
        res["teacher_bpc"] = tot / (n * T) / LN2
        pt = torch.from_numpy(np.asarray(lp[:2000], dtype=np.float32)).exp().sum(-1)
        res["topk_mass_mean"] = float(pt.mean())
        res["seconds"] = time.time() - t0
        print(json.dumps(res), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        return

    if a.mode == "score":
        res["bpc_fp"] = score(model, W)
        if a.qbits:
            QLinear.qbits = a.qbits
            res["bpc_q"] = score(model, W)
        print(json.dumps(res), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
        return

    tlp = tix = None
    if a.alpha > 0:
        tlp = torch.from_numpy(np.load(a.teacher + ".lp.npy", mmap_mode="r")[:, :, :a.K].astype(np.float32))
        tix = torch.from_numpy(np.load(a.teacher + ".idx.npy", mmap_mode="r")[:, :, :a.K].astype(np.int64))
        assert tlp.shape[0] == len(W)
    if a.init:
        QLinear.qbits = a.qbits
        res["bpc_start"] = score(model, W)
        print("start (q=%d) %.5f" % (a.qbits, res["bpc_start"]), flush=True)
    QLinear.qbits = a.qbits
    spe = len(W) // a.batch
    steps = int(a.epochs * spe)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    if a.sched.startswith("rewarm"):
        r0, wf, rf = (float(x) for x in a.sched.split(":")[1].replace("/", ",").split(","))
        warm = max(1, int(wf * steps))

        def mult(s):
            if s < warm:
                return r0 + (1 - r0) * 0.5 * (1 - math.cos(math.pi * s / warm))
            f = (s - warm) / max(1, steps - warm)
            return rf + (1 - rf) * 0.5 * (1 + math.cos(math.pi * min(1.0, f)))
    else:
        warm = max(1, steps // 30)

        def mult(s):
            return min(1, (s + 1) / warm) * (0.025 + 0.975 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, mult)
    gen = torch.Generator().manual_seed(1000 + a.data_seed)
    perm = torch.randperm(len(W), generator=gen)
    every = int(a.score_every * spe) if a.score_every else 0
    log, evals = [], []
    for s in range(steps):
        k = s % spe
        if k == 0 and s > 0:
            perm = torch.randperm(len(W), generator=gen)
        idx = perm[k * a.batch:(k + 1) * a.batch]
        w = W[idx]
        logits = model(w[:, :-1])
        ce = F.cross_entropy(logits.reshape(-1, 256), w[:, 1:].reshape(-1))
        loss = ce
        if a.alpha > 0:
            kd = kd_ce(logits, tlp[idx], tix[idx])
            loss = (1 - a.alpha) * ce + a.alpha * kd
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s % 500 == 0 or s == steps - 1:
            log.append((s, ce.item() / LN2, loss.item() / LN2, time.time() - t0))
            print(f"step {s}/{steps} ce {ce.item() / LN2:.4f} loss {loss.item() / LN2:.4f} t {time.time() - t0:.0f}s",
                  flush=True)
        if every and (s + 1) % every == 0 and s + 1 < steps:
            evals.append((round((s + 1) / spe, 3), score(model, W)))
            print("eval", evals[-1], flush=True)
    res.update(steps=steps, train_seconds=time.time() - t0, bpc_insample=score(model, W), evals=evals, log=log)
    if a.qbits:
        QLinear.qbits = 0
        res["bpc_insample_fpweights"] = score(model, W)
    print(json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)
    if a.save:
        torch.save(model.state_dict(), a.save)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
