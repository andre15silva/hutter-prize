#!/usr/bin/env python3
"""grad31.py: gradient of the summed training-package loss with respect to the effective int4 weights (q*s),
on CPU, for one shard of a fixed random document sample.

  grad31.py --state strict.tch --qrow qrow.npz --cfg arch.json --mode true|mid --shard i --nshards n
            --tokens-per-shard N --out shard.pt [--maxlen 16384] [--seed 31] [--check]

mode true : weights at the decoded container values (the strict model; --check verifies that bypassing the
            weight quantizers changes nothing on the first batch)
mode mid  : every weight with |q| >= 2 moved to the midpoint of its magnitude pair {2,3} {4,5} {6,7}
            (sign kept): w = sign(q) * (2*floor(|q|/2) + 0.5) * s.  |q| <= 1 unchanged.

Documents: all package documents with <= maxlen rows, shuffled with --seed; shard i takes documents i, i+n, ...
until it has N scored positions.  Batches of whole documents up to maxlen rows.
Saves {name: grad float32 [rows, cols]} (sum over tokens of d nats / d w_eff), plus n_scored, loss_nats, docs.
"""
import argparse
import re
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import cpu31  # noqa: E402
from tft import runner as tftrun  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--qrow", required=True)
ap.add_argument("--cfg", required=True)
ap.add_argument("--mode", choices=["true", "mid"], required=True)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--tokens-per-shard", type=int, default=250000)
ap.add_argument("--maxlen", type=int, default=16384)
ap.add_argument("--seed", type=int, default=31)
ap.add_argument("--batch-rows", type=int, default=4096, help="documents are grouped up to this many rows (a longer one runs alone)")
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--check", action="store_true")
ap.add_argument("--only", default=None, help="mode mid: move only the tensors whose name matches this regex (others stay exact)")
ap.add_argument("--kfac", action="store_true", help="also accumulate K-FAC factors A = sum x x^T (inputs as the weight sees them)"
                " and G = sum e e^T (output gradients) of every int4 linear layer")
ap.add_argument("--ckpt-above", type=int, default=6000, help="activation checkpointing only for batches longer than this")
ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(a.threads)
t0 = time.time()

raw, cfg = cpu31.build(a.cfg, a.state, a.qrow)
targets = [(n, o, qm) for n, o, qm in cpu31.weight_quantizers(raw) if hasattr(qm, "qrow")]
assert len(targets) == 155, len(targets)

# effective weights and integer codes, from the model's own quantizers
info = {}
with torch.no_grad():
    for n, o, qm in targets:
        w = o.weight
        weff = qm(w, initialize_scales_steps=None, return_ints=False).float()
        q = qm(w, initialize_scales_steps=None, return_ints=True)
        s = qm.scale.view(-1).to(qm.quant.scale_dtype).float()
        if qm.quant.epsilon is not None:
            s = torch.sign(s) * s.abs().clamp_min(qm.quant.epsilon)   # same guard as PerRowQuantize (sign of 0 -> 0 rows)
        rows = q.shape[0]
        s2 = s.view(rows, -1)
        assert s2.shape[1] == 1, (n, s2.shape)
        assert torch.equal(weff, q.float() * s2), "w_eff != q*s for " + n
        info[n] = (q.to(torch.int8), s2.clone(), weff.clone())

loader = tftrun.make_data_loader(1, torch.device("cpu"), 0, 1)
rowsb = loader._doc_rows
lens = np.diff(rowsb)
rng = np.random.default_rng(a.seed)
order = rng.permutation(len(lens))
order = order[lens[order] <= a.maxlen]
mine = order[a.shard::a.nshards]
print("model+loader %.0f s; %d documents <= %d rows; shard %d/%d has %d candidates" %
      (time.time() - t0, len(order), a.maxlen, a.shard, a.nshards, len(mine)), flush=True)

V = loader._vocabulary_size


def make_batch(docs):
    parts = [loader.zeilen(int(d)) for d in docs]
    L = sum(len(p[0]) for p in parts)
    it = torch.zeros((1, L), dtype=torch.int64)
    ot = torch.zeros((1, L), dtype=torch.int64)
    lm = torch.zeros((1, L), dtype=torch.bool)
    pr = torch.zeros((1, L, V), dtype=torch.float16)
    b = [0]
    pos = 0
    for eingabe, ziel, ziel_tok, bewerte, src, prior in parts:
        n = len(eingabe)
        it[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(eingabe))
        ot[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(ziel_tok))
        lm[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(bewerte))
        ps = np.where(prior >= 0, prior - 1, -1)
        ok = ps >= 0
        blk = np.asarray(loader._priors[np.where(ok, ps, 0)])
        if not ok.all():
            blk = np.array(blk, copy=True)
            blk[~ok] = loader._prior0_np
        pr[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(blk))
        pos += n
        b.append(pos)
    return dict(input_tokens=it, output_tokens=ot, loss_mask=lm, priors=pr,
                cumulative_sequence_lengths=torch.tensor([b], dtype=torch.int32))


def batches():
    cur, L = [], 0
    for d in mine:
        n = int(lens[d])
        if L + n > a.batch_rows and cur:
            yield cur
            cur, L = [], 0
        cur.append(d)
        L += n
    if cur:
        yield cur


if a.check:
    docs = next(iter(batches()))
    mb = make_batch(docs)
    with torch.no_grad():
        l_q = raw(**mb, override_window_size=None).item()
    print("check: loss with the weight quantizers %.6f nats over %d scored" % (l_q, int(mb["loss_mask"].sum())), flush=True)

# install the weights the pass uses, then bypass the quantizers
with torch.no_grad():
    for n, o, qm in targets:
        q, s2, weff = info[n]
        if a.mode == "true" or (a.only and not re.search(a.only, n)):
            w = weff
        else:
            qa = q.abs().to(torch.int64)
            mid = torch.where(qa >= 2, (2 * (qa // 2)).float() + 0.5, qa.float())
            w = torch.sign(q.float()) * mid * s2
        o.weight.data.copy_(w.view_as(o.weight))
cpu31.bypass_weight_quant_targets = [qm for _, _, qm in targets]
for qm in cpu31.bypass_weight_quant_targets:
    qm.forward = lambda input, initialize_scales_steps=None, return_ints=False: input
raw.training = True   # top module only: turns on upstream's per-sub-layer activation checkpointing (values unchanged)
for p in raw.parameters():
    p.requires_grad_(False)
for n, o, qm in targets:
    o.weight.requires_grad_(True)
    o.weight.grad = None

if a.check and a.mode == "true":
    with torch.no_grad():
        l_b = raw(**mb, override_window_size=None).item()
    print("check: loss with the quantizers bypassed %.6f (diff %.3e)" % (l_b, l_b - l_q), flush=True)

KF = {"on": False}
kA, kG = {}, {}
if a.kfac:
    for n, o, qm in targets:
        if not isinstance(o, cpu31.PM.CastedLinear):
            continue

        def fhook(mod, inp, outp, n=n):
            if not KF["on"]:
                return
            with torch.no_grad():
                x = inp[0]
                if mod.quantize_activation is not None:
                    x = mod.quantize_activation(x, initialize_scales_steps=None, return_ints=False)
                x2 = x.reshape(-1, x.shape[-1]).double()
                kA[n] = kA.get(n, 0) + x2.T @ x2

            def ghook(gr, n=n):
                e = gr.reshape(-1, gr.shape[-1]).double()
                kG[n] = kG.get(n, 0) + e.T @ e
            outp.register_hook(ghook)
        o.register_forward_hook(fhook)
    print("kfac hooks on %d linear layers" % sum(isinstance(o, cpu31.PM.CastedLinear) for _, o, _ in targets), flush=True)

n_scored = 0
loss_sum = 0.0
used = []
tb = time.time()
def rss():
    d = {}
    for line in open("/proc/self/status"):
        if line.startswith(("VmRSS", "RssAnon", "RssFile", "VmHWM")):
            k, v = line.split(":")
            d[k] = int(v.split()[0]) // 1024
    return "RSS %(VmRSS)d MB (anon %(RssAnon)d, file %(RssFile)d, peak %(VmHWM)d)" % d


print("before passes:", rss(), flush=True)
prof_left = int(os.environ.get("G31_PROFILE", "0"))
for docs in batches():
    t1 = time.time()
    mb = make_batch(docs)
    t2 = time.time()
    if prof_left:
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            loss = raw(**mb, override_window_size=None)
            loss.backward()
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=30), flush=True)
        prof_left -= 1
    else:
        raw.training = mb["input_tokens"].shape[1] > a.ckpt_above
        KF["on"] = True
        loss = raw(**mb, override_window_size=None)
        KF["on"] = False
        t3 = time.time()
        loss.backward()
        print("  times: batch %.1f s, forward %.1f s, backward %.1f s; %s" % (t2 - t1, t3 - t2, time.time() - t3, rss()), flush=True)
    ns = int(mb["loss_mask"].sum())
    n_scored += ns
    loss_sum += loss.item()
    used += [int(d) for d in docs]
    el = time.time() - tb
    print("batch %d docs %d rows: scored %d total %d, %.4f bits/tok so far, %.0f scored/s" %
          (len(docs), mb["input_tokens"].shape[1], ns, n_scored, loss_sum / n_scored / np.log(2), n_scored / el), flush=True)
    if n_scored >= a.tokens_per_shard:
        break

out = {"kfacA": {n: v.float() for n, v in kA.items()}, "kfacG": {n: v.float() for n, v in kG.items()}} if a.kfac else {}
out.update({"mode": a.mode, "n_scored": n_scored, "loss_nats": loss_sum, "docs": used, "seed": a.seed,
       "shard": a.shard, "nshards": a.nshards, "maxlen": a.maxlen,
       "grad": {n: o.weight.grad.detach().float().view(info[n][0].shape).clone() for n, o, _ in targets}})
if a.shard == 0:
    out["q"] = {n: info[n][0] for n in info}
    out["s"] = {n: info[n][1].view(-1) for n in info}
torch.save(out, a.out + ".tmp")
os.replace(a.out + ".tmp", a.out)
print("done: %d scored, %.4f bits/tok, %.0f s total" % (n_scored, loss_sum / n_scored / np.log(2), time.time() - t0), flush=True)
