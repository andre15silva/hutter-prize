#!/usr/bin/env python3
"""Slot 27 CPU proxy: does a teacher signal (knowledge distillation, soft targets) lower the IN-SAMPLE cross-entropy of
a capacity-limited student trained many epochs on fixed data -- the regime of the shipped transformer (trained and
scored on enwik9)?  Also: does self-distillation from the full-precision parent shrink the int4 QAT gap?

Architecture = slot 25's proxy (harness/slot25/proxy/loop_proxy.py on exp/25-looped-depth) without extra ops:
byte transformer, Attention Residuals "replace" mode with blocks of 2 layers, ReLU^2 MLP, pre-norm.  The state dict is
key-compatible with slot 25's base.pt (d128 L8), which serves as the teacher's starting point.

Training uses fixed non-overlapping windows of ctx bytes (shuffled per epoch) so that teacher log-probs can be
precomputed once per window (fp16 memmap).  All arms (CE and KD) use the same windows, order and init seed.

Modes
  ft      continue training a checkpoint (teacher fine-tune on the student's slice), CE only
  logits  write teacher log-probs for every training window: [nwin, ctx, 256] fp16
  train   student: from scratch (or --init), loss = (1-a)*CE + a*KL(p_T || p_S), optional --qat (int4 per-row STE)
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6
QAT = {"on": False, "qmax": 7}


def rms(x):
    return F.rms_norm(x, (x.shape[-1],))


def qw(w):
    """int4 symmetric per-row fake quantisation with a straight-through estimator"""
    if not QAT["on"]:
        return w
    qm = QAT["qmax"]
    s = w.detach().abs().amax(1, keepdim=True).clamp_min(1e-8) / qm
    wq = torch.round(w / s).clamp(-qm, qm) * s
    return w + (wq - w).detach()


class Mixer(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        for w in (self.qkv.weight, self.o.weight):
            nn.init.normal_(w, 0, 1 / math.sqrt(d))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = F.linear(x, qw(self.qkv.weight)).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return F.linear(a.transpose(1, 2).reshape(B, T, d), qw(self.o.weight))


class MLP(nn.Module):
    def __init__(self, d, m):
        super().__init__()
        self.up = nn.Linear(d, m, bias=False)
        self.down = nn.Linear(m, d, bias=False)
        nn.init.normal_(self.up.weight, 0, 1 / math.sqrt(d))
        nn.init.normal_(self.down.weight, 0, 1 / math.sqrt(m))

    def forward(self, x):
        return F.linear(F.relu(F.linear(x, qw(self.up.weight))).square(), qw(self.down.weight))


def depth_mix(sources, w):
    lg = torch.stack([(v @ w) * torch.rsqrt(v.pow(2).mean(-1) + EPS) for v in sources], 0)
    p = lg.softmax(0)
    out = p[0].unsqueeze(-1) * sources[0]
    for i in range(1, len(sources)):
        out = out + p[i].unsqueeze(-1) * sources[i]
    return out


class Net(nn.Module):
    def __init__(self, L, d, h, m, ctx):
        super().__init__()
        self.L, self.d = L, d
        self.mixers = nn.ModuleList([Mixer(d, h) for _ in range(L)])
        self.mlps = nn.ModuleList([MLP(d, m) for _ in range(L)])
        self.q = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(2 * L + 1)])
        self.emb = nn.Embedding(256, d)
        nn.init.normal_(self.emb.weight, 0, 1.0)
        self.pos = nn.Parameter(torch.zeros(ctx, d))
        self.head = nn.Linear(d, 256, bias=False)
        nn.init.normal_(self.head.weight, 0, 1 / math.sqrt(d))

    def forward(self, x):
        T = x.shape[1]
        x0 = rms(self.emb(x)) + self.pos[:T]
        return self._fwd(x0)

    def _fwd(self, x0):
        done = [x0]
        partial = None
        cur = 0
        for l in range(self.L):
            for kind, j, mod in (("mix", 2 * l, self.mixers[l]), ("mlp", 2 * l + 1, self.mlps[l])):
                blk = l // 2
                if blk != cur:
                    if partial is not None:
                        done.append(partial)
                    partial = None
                    cur = blk
                h = depth_mix(done + ([partial] if partial is not None else []), self.q[j])
                out = mod(rms(h))
                partial = out if partial is None else partial + out
        if partial is not None:
            done.append(partial)
        h = depth_mix(done, self.q[2 * self.L])
        return self.head(rms(h))

    def nparams(self):
        return sum(p.numel() for p in self.parameters())


def load_data(path, offset, nbytes, heldout):
    with open(path, "rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(nbytes + 1 + heldout), dtype=np.uint8)
    return (torch.from_numpy(raw[:nbytes + 1].astype(np.int64)),
            torch.from_numpy(raw[nbytes + 1:].astype(np.int64)))


@torch.no_grad()
def score(model, seq, limit, ctx):
    """bits/byte, windows of ctx at stride ctx/2, second half scored (same as slot 25)"""
    model.eval()
    half = ctx // 2
    n = min(len(seq), limit)
    tot, cnt = 0.0, 0
    starts = list(range(0, n - ctx - 1, half))
    for i in range(0, len(starts), 64):
        ss = starts[i:i + 64]
        xb = torch.stack([seq[j:j + ctx] for j in ss])
        yb = torch.stack([seq[j + 1:j + ctx + 1] for j in ss])
        lp = F.cross_entropy(model(xb)[:, half:].reshape(-1, 256), yb[:, half:].reshape(-1), reduction="sum")
        tot += lp.item()
        cnt += yb[:, half:].numel()
    model.train()
    return tot / cnt / math.log(2)


@torch.no_grad()
def window_ce(model, tr, ctx, nwin):
    """bits/byte over all fixed training windows (every position) = the training objective's in-sample value"""
    model.eval()
    tot = 0.0
    for i in range(0, nwin, 64):
        idx = torch.arange(i, min(nwin, i + 64))
        xb = torch.stack([tr[j * ctx:j * ctx + ctx] for j in idx.tolist()])
        yb = torch.stack([tr[j * ctx + 1:j * ctx + ctx + 1] for j in idx.tolist()])
        tot += F.cross_entropy(model(xb).reshape(-1, 256), yb.reshape(-1), reduction="sum").item()
    model.train()
    return tot / (nwin * ctx) / math.log(2)


def build(a, pre):
    return Net(getattr(a, pre + "L"), getattr(a, pre + "d"), getattr(a, pre + "heads"), getattr(a, pre + "m"), a.ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ft", "logits", "train"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--offset", type=int, default=300_000_000)
    ap.add_argument("--bytes", type=int, default=8_000_000)
    ap.add_argument("--heldout", type=int, default=1_000_000)
    ap.add_argument("--ctx", type=int, default=256)
    for pre, (L, d, h, m) in (("", (4, 64, 2, 256)), ("t_", (8, 128, 4, 512))):
        ap.add_argument(f"--{pre}L", type=int, default=L)
        ap.add_argument(f"--{pre}d", type=int, default=d)
        ap.add_argument(f"--{pre}heads", type=int, default=h)
        ap.add_argument(f"--{pre}m", type=int, default=m)
    ap.add_argument("--teacher_arch", action="store_true", help="logits/ft mode: model uses the t_* shape")
    ap.add_argument("--epochs", type=float, default=16)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--rewarm", default="", help="start mult, warm frac, final mult (fine-tune schedule)")
    ap.add_argument("--alpha", type=float, default=0.0, help="KD weight")
    ap.add_argument("--tau", type=float, default=1.0, help="KD temperature")
    ap.add_argument("--kd_logits", default="", help="memmap of teacher log-probs [nwin, ctx, 256] fp16")
    ap.add_argument("--qat", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--init", default="")
    ap.add_argument("--save", default="")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--score_every", type=float, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    tr, ho = load_data(a.data, a.offset, a.bytes, a.heldout)
    nwin = a.bytes // a.ctx
    res = dict(vars(a))
    pre = "t_" if a.teacher_arch else ""
    model = build(a, pre)
    if a.init:
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=True), strict=True)
    QAT["on"] = a.qat
    res["params"] = model.nparams()
    t0 = time.time()

    if a.mode == "logits":
        mm = np.lib.format.open_memmap(a.out + ".npy", mode="w+", dtype=np.float16, shape=(nwin, a.ctx, 256))
        model.eval()
        with torch.no_grad():
            for i in range(0, nwin, 64):
                idx = list(range(i, min(nwin, i + 64)))
                xb = torch.stack([tr[j * a.ctx:j * a.ctx + a.ctx] for j in idx])
                mm[i:i + len(idx)] = model(xb).float().log_softmax(-1).numpy().astype(np.float16)
        mm.flush()
        res.update(seconds=time.time() - t0, bpc_train=score(model, tr, 2_000_000, a.ctx),
                   bpc_heldout=score(model, ho, a.heldout, a.ctx), bpc_windows=window_ce(model, tr, a.ctx, nwin))
        print(json.dumps(res), flush=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        return

    kd = None
    if a.alpha > 0:
        kd = np.load(a.kd_logits, mmap_mode="r")
        assert kd.shape == (nwin, a.ctx, 256), kd.shape
        kd = torch.from_numpy(np.ascontiguousarray(kd))  # load into RAM (fp16)
    if a.init:
        res["bpc_train_at_init"] = score(model, tr, 2_000_000, a.ctx)
        print("init in-sample %.4f" % res["bpc_train_at_init"], flush=True)
    spe = nwin // a.batch
    steps = int(a.epochs * spe)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    if a.rewarm:
        r0, wf, rf = (float(x) for x in a.rewarm.split(","))
        warm = max(1, int(wf * steps))

        def mult(s):
            if s < warm:
                return r0 + (1 - r0) * 0.5 * (1 - math.cos(math.pi * s / warm))
            f = (s - warm) / max(1, steps - warm)
            return rf + (1 - rf) * 0.5 * (1 + math.cos(math.pi * min(1.0, f)))
    else:
        warm = max(1, steps // 30)

        def mult(s):
            return min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, mult)
    gen = torch.Generator().manual_seed(1000 + a.data_seed)
    perm, pi = torch.randperm(nwin, generator=gen), 0
    log, evals = [], []
    every = int(a.score_every * spe) if a.score_every else 0
    for s in range(steps):
        if pi + a.batch > nwin:
            perm, pi = torch.randperm(nwin, generator=gen), 0
        idx = perm[pi:pi + a.batch]
        pi += a.batch
        il = idx.tolist()
        xb = torch.stack([tr[j * a.ctx:j * a.ctx + a.ctx] for j in il])
        yb = torch.stack([tr[j * a.ctx + 1:j * a.ctx + a.ctx + 1] for j in il])
        logits = model(xb).view(-1, 256)
        ce = F.cross_entropy(logits, yb.view(-1))
        loss = ce
        if kd is not None:
            lt = kd[idx].view(-1, 256).float()
            if a.tau != 1.0:
                lt = (lt / a.tau).log_softmax(-1)
            ls = (logits / a.tau).log_softmax(-1)
            kl = (lt.exp() * (lt - ls)).sum(-1).mean() * (a.tau ** 2)
            loss = (1 - a.alpha) * ce + a.alpha * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s % 200 == 0 or s == steps - 1:
            log.append((s, ce.item() / math.log(2), loss.item(), time.time() - t0))
            print(f"step {s}/{steps} ce {ce.item() / math.log(2):.4f} loss {loss.item():.4f} t {time.time() - t0:.0f}s",
                  flush=True)
        if every and (s + 1) % every == 0 and s + 1 < steps:
            evals.append(((s + 1) / spe, score(model, tr, 2_000_000, a.ctx)))
            print("eval", evals[-1], flush=True)
    res.update(steps=steps, train_seconds=time.time() - t0, bpc_train=score(model, tr, 2_000_000, a.ctx),
               bpc_heldout=score(model, ho, a.heldout, a.ctx), bpc_windows=window_ce(model, tr, a.ctx, nwin),
               evals=evals, log=log, threads=torch.get_num_threads())
    print(json.dumps({k: v for k, v in res.items() if k != "log"}), flush=True)
    if a.save:
        torch.save(model.state_dict(), a.save)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
