#!/usr/bin/env python3
"""Slot 25 CPU proxy: compute without bytes = extra passes of existing sub-layers (looped depth), retrofitted with a
function-preserving init onto a trained model.

Small byte-level transformer with the shipped model's depth wiring: Attention Residuals "replace" mode with blocks of 2
layers (every sub-layer reads a softmax mix, logit w.rmsnorm(v), over [x0] + completed block sums + the running partial
sum of the current block; the read is rms-normalised before the sub-layer), ReLU^2 MLP, pre-norm sub-layers.

Extra passes ("ops") re-run an existing mixer or MLP (shared weights, zero extra bytes except one 128-d depth query and
one scalar gate per op). Their output is multiplied by gscale*g with g = 0 at insertion and added to the partial sum of
the block they sit in, so at insertion the network computes EXACTLY the same function (partial + 0 = partial; the
gated op's reads influence nothing). Optionally the op owns new weights (copied from the source) = a unique layer.

Modes
  base     train the plain L-layer model from scratch                               -> ckpt
  ft       load a base ckpt, insert ops (--ops), check bit-exact preservation, continue training with a rewarm cosine
  scratch  train a model with ops from scratch (gates start at 1, no preservation)

--ops grammar: ';'-separated insertions  AFTER:KIND:SRC[:u]   (AFTER = original layer index the op follows,
KIND = mix | mlp | layer (= mix then mlp), SRC = layer whose weights are re-used, ':u' = own copy of the weights).
  e.g. "3:layer:2;3:layer:3" = second pass of block (2,3) inserted after layer 3.
"""
import argparse, json, math, os, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


def rms(x):
    return F.rms_norm(x, (x.shape[-1],))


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
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (t.view(B, T, self.h, -1).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(a.transpose(1, 2).reshape(B, T, d))


class MLP(nn.Module):
    def __init__(self, d, m):
        super().__init__()
        self.up = nn.Linear(d, m, bias=False)
        self.down = nn.Linear(m, d, bias=False)
        nn.init.normal_(self.up.weight, 0, 1 / math.sqrt(d))
        nn.init.normal_(self.down.weight, 0, 1 / math.sqrt(m))

    def forward(self, x):
        return self.down(F.relu(self.up(x)).square())


def depth_mix(sources, w):
    lg = torch.stack([(v @ w) * torch.rsqrt(v.pow(2).mean(-1) + EPS) for v in sources], 0)
    p = lg.softmax(0)
    out = p[0].unsqueeze(-1) * sources[0]
    for i in range(1, len(sources)):
        out = out + p[i].unsqueeze(-1) * sources[i]
    return out


def parse_ops(spec):
    ops = []
    for part in [p for p in (spec or "").split(";") if p.strip()]:
        f = part.strip().split(":")
        after, kind, src = int(f[0]), f[1], int(f[2])
        uniq = len(f) > 3 and f[3] == "u"
        kinds = ["mix", "mlp"] if kind == "layer" else [kind]
        for k in kinds:
            ops.append(dict(after=after, kind=k, src=src, uniq=uniq))
    return ops


class Net(nn.Module):
    def __init__(self, L, d, h, m, ctx, ops_spec="", gscale=10.0, gate_init=0.0):
        super().__init__()
        self.L, self.d, self.gscale = L, d, gscale
        self.mixers = nn.ModuleList([Mixer(d, h) for _ in range(L)])
        self.mlps = nn.ModuleList([MLP(d, m) for _ in range(L)])
        self.q = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(2 * L + 1)])  # mix,mlp per layer; final
        self.emb = nn.Embedding(256, d)
        nn.init.normal_(self.emb.weight, 0, 1.0)
        self.pos = nn.Parameter(torch.zeros(ctx, d))
        self.head = nn.Linear(d, 256, bias=False)
        nn.init.normal_(self.head.weight, 0, 1 / math.sqrt(d))
        # extra ops
        self.extra = parse_ops(ops_spec)
        self.xq = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in self.extra])
        self.xg = nn.ParameterList([nn.Parameter(torch.full((1,), gate_init)) for _ in self.extra])
        self.xmod = nn.ModuleList()
        self.xmod_idx = []
        for op in self.extra:
            if op["uniq"]:
                self.xmod_idx.append(len(self.xmod))
                self.xmod.append(Mixer(d, h) if op["kind"] == "mix" else MLP(d, m))
            else:
                self.xmod_idx.append(-1)
        # execution plan: (kind, module getter, query param, gate param or None, block)
        plan = []
        for l in range(L):
            plan.append(("mix", ("m", l), ("q", 2 * l), None, l // 2))
            plan.append(("mlp", ("p", l), ("q", 2 * l + 1), None, l // 2))
            for j, op in enumerate(self.extra):
                if op["after"] == l:
                    mod = ("x", self.xmod_idx[j]) if op["uniq"] else (("m" if op["kind"] == "mix" else "p"), op["src"])
                    plan.append((op["kind"], mod, ("xq", j), j, l // 2))
        self.plan = plan

    def _mod(self, ref):
        t, i = ref
        return self.mixers[i] if t == "m" else self.mlps[i] if t == "p" else self.xmod[i]

    def _q(self, ref):
        t, i = ref
        return self.q[i] if t == "q" else self.xq[i]

    def init_extra_from_base(self, qinit="src"):
        """after loading base weights: depth queries of extra ops copied from the source sub-layer's query (or 0),
        unique modules copied from their source, gates as constructed (0 = function-preserving)"""
        with torch.no_grad():
            for j, op in enumerate(self.extra):
                srcq = self.q[2 * op["src"] + (0 if op["kind"] == "mix" else 1)]
                if qinit == "src":
                    self.xq[j].copy_(srcq)
                if op["uniq"]:
                    src = self.mixers[op["src"]] if op["kind"] == "mix" else self.mlps[op["src"]]
                    self.xmod[self.xmod_idx[j]].load_state_dict(src.state_dict())

    def forward(self, x):
        T = x.shape[1]
        x0 = rms(self.emb(x)) + self.pos[:T]
        done = [x0]
        partial = None
        cur = 0
        for kind, mref, qref, g, blk in self.plan:
            if blk != cur:
                if partial is not None:
                    done.append(partial)
                partial = None
                cur = blk
            h = depth_mix(done + ([partial] if partial is not None else []), self._q(qref))
            out = self._mod(mref)(rms(h))
            if g is not None:
                out = out * (self.gscale * self.xg[g])
            partial = out if partial is None else partial + out
        if partial is not None:
            done.append(partial)
        h = depth_mix(done, self.q[2 * self.L])
        return self.head(rms(h))

    def shipped_params(self):
        n = sum(p.numel() for p in self.parameters())
        return n

    def macs_per_token(self, ctx):
        d = self.d
        m = self.mlps[0].up.weight.shape[0]
        mix = 4 * d * d + 2 * (ctx / 2) * d
        mlp = 2 * d * m
        return sum(mix if k == "mix" else mlp for k, *_ in self.plan) + 256 * d


def load_data(path, offset, nbytes, heldout):
    with open(path, "rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(nbytes + heldout), dtype=np.uint8)
    return (torch.from_numpy(raw[:nbytes].astype(np.int64)), torch.from_numpy(raw[nbytes:].astype(np.int64)))


@torch.no_grad()
def score(model, seq, limit, ctx):
    """bits/byte, non-overlapping halves: windows of ctx at stride ctx/2, second half scored"""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["base", "ft", "scratch"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--offset", type=int, default=300_000_000)
    ap.add_argument("--bytes", type=int, default=16_000_000)
    ap.add_argument("--heldout", type=int, default=1_000_000)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--m", type=int, default=512)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--ops", default="")
    ap.add_argument("--gscale", type=float, default=10.0)
    ap.add_argument("--gate_init", type=float, default=None, help="default 0 for ft, 1/gscale for scratch")
    ap.add_argument("--qinit", default="src", choices=["src", "zero"])
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--rewarm", default="0.1,0.02,0.025", help="ft: start mult, warm frac, final mult")
    ap.add_argument("--seed", type=int, default=0, help="model init seed")
    ap.add_argument("--data_seed", type=int, default=0)
    ap.add_argument("--init", default="", help="base ckpt for ft")
    ap.add_argument("--save", default="")
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--score_every", type=float, default=0, help="epochs between in-run in-sample scores (0 = end)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    tr, ho = load_data(a.data, a.offset, a.bytes, a.heldout)
    gi = a.gate_init if a.gate_init is not None else (0.0 if a.mode == "ft" else 1.0 / a.gscale)
    ops = a.ops if a.mode != "base" else ""
    model = Net(a.L, a.d, a.heads, a.m, a.ctx, ops, a.gscale, gi)
    res = dict(vars(a))
    if a.mode == "ft":
        sd = torch.load(a.init, map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert all(k.startswith(("xq.", "xg.", "xmod.")) for k in missing), missing
        model.init_extra_from_base(a.qinit)
        # bit-exact function preservation at insertion (only meaningful with gate 0)
        base = Net(a.L, a.d, a.heads, a.m, a.ctx, "", a.gscale)
        base.load_state_dict(sd, strict=True)
        g = torch.Generator().manual_seed(123)
        st = torch.randint(0, len(tr) - a.ctx - 1, (8,), generator=g)
        xb = torch.stack([tr[i:i + a.ctx] for i in st])
        with torch.no_grad():
            y0, y1 = base(xb), model(xb)
        res["preserve_maxabs"] = float((y0 - y1).abs().max())
        res["preserve_exact"] = bool(torch.equal(y0, y1))
        res["bpc_train_at_insert"] = score(model, tr, 2_000_000, a.ctx)
        print("insert: exact=%s maxabs=%.3g in-sample %.4f" % (res["preserve_exact"], res["preserve_maxabs"],
                                                               res["bpc_train_at_insert"]), flush=True)
        del base
    nseq = len(tr) // a.ctx
    steps = int(a.epochs * nseq / a.batch)
    if a.max_steps:
        steps = min(steps, a.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    if a.mode == "ft":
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
    t0 = time.time()
    log, evals = [], []
    every = int(a.score_every * nseq / a.batch) if a.score_every else 0
    for s in range(steps):
        st = torch.randint(0, len(tr) - a.ctx - 1, (a.batch,), generator=gen)
        xb = torch.stack([tr[i:i + a.ctx] for i in st])
        yb = torch.stack([tr[i + 1:i + a.ctx + 1] for i in st])
        loss = F.cross_entropy(model(xb).view(-1, 256), yb.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s % 200 == 0 or s == steps - 1:
            gates = [round(a.gscale * float(g), 4) for g in model.xg]
            log.append((s, loss.item() / math.log(2), time.time() - t0, gates))
            print(f"step {s}/{steps} bpc {loss.item() / math.log(2):.4f} t {time.time() - t0:.0f}s gates {gates}",
                  flush=True)
        if every and (s + 1) % every == 0 and s + 1 < steps:
            evals.append((s + 1, score(model, tr, 2_000_000, a.ctx)))
            print("eval", evals[-1], flush=True)
    res.update(params=model.shipped_params(), macs_per_token=model.macs_per_token(a.ctx), steps=steps,
               train_seconds=time.time() - t0, bpc_train=score(model, tr, 2_000_000, a.ctx),
               bpc_heldout=score(model, ho, a.heldout, a.ctx), evals=evals, log=log,
               gates_final=[a.gscale * float(g) for g in model.xg], threads=torch.get_num_threads())
    print(json.dumps({k: v for k, v in res.items() if k not in ("log",)}), flush=True)
    if a.save:
        torch.save(model.state_dict(), a.save)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
