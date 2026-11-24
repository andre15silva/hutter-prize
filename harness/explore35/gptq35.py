#!/usr/bin/env python3
"""gptq35.py: input-coupled (GPTQ/OBQ-style) re-rounding of a QAT model's int4 codes, CPU only.

The QAT trainer rounds every latent weight on its own (round-to-nearest of w_lat / s, the STE forward).  Slot 35's
coup35.py found that the gradient energy at the codes matches independent rounding errors in the K-FAC quadratic, and
that input-coupled rounding would remove ~half of that rounding loss in the high-rate limit.  This script tests it on
the real model: same latent weights, same row scales, same per-row level limits, same grid; only the rounding rule
changes (GPTQ error feedback through the input covariance A of each layer).

Everything runs in the latent model's own unit order (the container permutes interchangeable units, so slot 31's
K-FAC factors, in container order, are not reused):
  1. build the latent QAT model (fp32 phase, quantizers on = round-to-nearest) and, as a check, the strict model of
     the exported container; compare their loss on the first evaluation batch (same function up to unit order)
  2. A = sum of x x^T of the (activation-quantized) inputs of every int4 linear layer, forward only, on documents of
     shards --ashards of slot 31's seed-31 order
  3. GPTQ codes per layer (and rate-penalised variants, --lams)
  4. paired forward-only loss of all code sets on held-out documents (shards --eshards, disjoint from step 2)
Run from $HP_T3/tree inside hp_train_env (see gptq35.sbatch).
"""
import argparse
import math
import os
import re
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/31/harness/explore31")
import cpu31  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", required=True)
ap.add_argument("--strict", required=True)
ap.add_argument("--qrow-strict", required=True)
ap.add_argument("--latent", required=True)
ap.add_argument("--qrow-latent", required=True)
ap.add_argument("--damp", type=float, default=0.01)
ap.add_argument("--lams", default="0", help="comma list of rate penalties; 0 = plain GPTQ")
ap.add_argument("--atokens", type=int, default=400000)
ap.add_argument("--etokens", type=int, default=400000)
ap.add_argument("--ashards", default="0,1,2,3")
ap.add_argument("--eshards", default="10,11,12,13")
ap.add_argument("--subsets", default="", help="extra eval sets: name=regex;... applied to the lam=first GPTQ codes")
ap.add_argument("--nshards", type=int, default=20)
ap.add_argument("--maxlen", type=int, default=16384)
ap.add_argument("--batch-rows", type=int, default=4096)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--out", required=True)
ap.add_argument("--load-a", default=None)
a = ap.parse_args()
torch.set_num_threads(a.threads)
t0 = time.time()


def log(*x):
    print("[%6.0f s]" % (time.time() - t0), *x, flush=True)


raw, cfg = cpu31.build(a.cfg, a.latent, a.qrow_latent)
ref, _ = cpu31.build(a.cfg, a.strict, a.qrow_strict)
targets = [(n, o, qm) for n, o, qm in cpu31.weight_quantizers(raw) if hasattr(qm, "qrow")]
assert len(targets) == 155, len(targets)


def scale_of(qm):
    sc = qm.scale.view(-1).to(qm.quant.scale_dtype).float()
    if qm.quant.epsilon is not None:
        sc = torch.sign(sc) * sc.abs().clamp_min(qm.quant.epsilon)
    return sc


X, Q0, S, QMAX = {}, {}, {}, {}
with torch.no_grad():
    for n, o, qm in targets:
        q = qm(o.weight, initialize_scales_steps=None, return_ints=True)
        rows = q.shape[0]
        Q0[n] = q.view(rows, -1).to(torch.int8).numpy()
        s = scale_of(qm).double()
        S[n] = s.numpy()
        sd = s.clone()
        sd[sd == 0] = 1.0
        X[n] = (o.weight.detach().double().view(rows, -1) / sd.view(-1, 1)).numpy()
        QMAX[n] = qm.qrow.view(-1).double().numpy()
u = np.concatenate([(X[n] - Q0[n]).ravel() for n in X])
log("latent offsets u = w/s - q (all int4 weights): mean |u| %.4f, E[u^2] %.4f, share |u| > 0.5: %.5f"
    % (np.abs(u).mean(), (u ** 2).mean(), (np.abs(u) > 0.5).mean()))

from tft import runner as tftrun  # noqa: E402
loader = tftrun.make_data_loader(1, torch.device("cpu"), 0, 1)
lens = np.diff(loader._doc_rows)
order = np.random.default_rng(31).permutation(len(lens))
order = order[lens[order] <= a.maxlen]
V = loader._vocabulary_size


def docs_of(shards):
    out = []
    for sh in [int(x) for x in shards.split(",")]:
        out += list(order[sh::a.nshards])
    return out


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


def batches(docs):
    cur, L = [], 0
    for d in docs:
        n = int(lens[d])
        if L + n > a.batch_rows and cur:
            yield cur
            cur, L = [], 0
        cur.append(d)
        L += n
    if cur:
        yield cur


# ---- 1. same function check on the first evaluation batch
edocs = docs_of(a.eshards)
first = make_batch(next(iter(batches(edocs))))
with torch.no_grad():
    l_lat = float(raw(**first, override_window_size=None).item())
    l_ref = float(ref(**first, override_window_size=None).item())
log("check: latent model with round-to-nearest %.4f nats, exported strict model %.4f nats (diff %.2e) on %d scored"
    % (l_lat, l_ref, l_lat - l_ref, int(first["loss_mask"].sum())))
del ref

# ---- 2. input covariances
A = {}
KF = {"on": False}
if a.load_a:
    A = dict(np.load(a.load_a))
lin = {n: o for n, o, _ in targets if isinstance(o, cpu31.PM.CastedLinear)}


def mk_hook(n):
    def fhook(mod, inp, outp):
        if not KF["on"]:
            return
        x = inp[0]
        if mod.quantize_activation is not None:
            x = mod.quantize_activation(x, initialize_scales_steps=None, return_ints=False)
        x2 = x.reshape(-1, x.shape[-1]).double()
        A[n] = A.get(n, 0) + x2.T @ x2
    return fhook


hooks = [o.register_forward_hook(mk_hook(n)) for n, o in lin.items()] if not a.load_a else []
na = 0
with torch.no_grad():
    for docs in (batches(docs_of(a.ashards)) if not a.load_a else []):
        mb = make_batch(docs)
        KF["on"] = True
        raw(**mb, override_window_size=None)
        KF["on"] = False
        na += int(mb["loss_mask"].sum())
        if na >= a.atokens:
            break
for h in hooks:
    h.remove()
if not a.load_a:
    A = {n: v.numpy() for n, v in A.items()}
    np.savez(a.out + "_A.npz", **A)
log("input covariances of %d linear layers from %d scored tokens" % (len(A), na))


# ---- 3. GPTQ
def ent_bits(c):
    _, k = np.unique(c, return_counts=True)
    return float(-(k * np.log2(k / k.sum())).sum())


def gptq(n, lam):
    q0 = Q0[n]
    H = A[n].copy()
    d = np.diag(H).copy()
    dead = d <= 0
    H[dead, dead] = 1.0
    H += a.damp * d[~dead].mean() * np.eye(H.shape[0])
    perm = np.argsort(-np.diag(H))
    inv = np.argsort(perm)
    Hp = H[np.ix_(perm, perm)]
    Xp = X[n][:, perm].copy()
    U = np.linalg.cholesky(np.linalg.inv(Hp)).T            # Hinv = U^T U, upper (GPTQ)
    qm_ = QMAX[n]
    levels = np.arange(-7, 8, dtype=np.float64)
    if lam > 0:
        vals, cnt = np.unique(q0, return_counts=True)
        rate = {int(v): -math.log2(c / cnt.sum()) for v, c in zip(vals, cnt)}
        R = np.array([rate.get(int(k), 14.0) for k in levels])
        forbid = np.abs(levels)[None, :] > qm_[:, None]
    Q = np.zeros_like(Xp)
    for j in range(Xp.shape[1]):
        x = Xp[:, j]
        dj = U[j, j]
        if lam > 0:
            cost = (x[:, None] - levels[None, :]) ** 2 + lam * R[None, :]   # code units: one step^2 vs lam * bits
            cost[forbid] = np.inf
            qj = levels[np.argmin(cost, 1)]
        else:
            qj = np.clip(np.round(x), -qm_, qm_)
        Q[:, j] = qj
        err = (x - qj) / dj
        Xp[:, j + 1:] -= np.outer(err, U[j, j + 1:])
    q1 = Q[:, inv].astype(np.int8)
    q1[:, dead] = q0[:, dead]
    q1[S[n] == 0, :] = q0[S[n] == 0, :]
    e0 = (X[n] - q0) * S[n][:, None]
    e1 = (X[n] - q1) * S[n][:, None]
    l0 = float(np.einsum("oi,ij,oj->", e0, A[n], e0))
    l1 = float(np.einsum("oi,ij,oj->", e1, A[n], e1))
    return q1, l1 / max(l0, 1e-30)


sets = [("base", Q0)]
lams = [float(x) for x in a.lams.split(",")]
for lam in lams:
    codes = dict(Q0)
    h0 = h1 = nw = 0.0
    ratios = []
    for n in A:
        q1, r = gptq(n, lam)
        codes[n] = q1
        h0 += ent_bits(Q0[n])
        h1 += ent_bits(q1)
        nw += q1.size
        ratios.append((r, n, float((q1 != Q0[n]).mean())))
    rr = np.array([r for r, _, _ in ratios])
    log("GPTQ lam=%g: layer-output error (A metric) ratio GPTQ/RTN median %.3f, min %.3f, max %.3f; codes changed %.3f;"
        " order-0 entropy %.1f -> %.1f KB per copy (%+.1f KB)" %
        (lam, np.median(rr), rr.min(), rr.max(), np.mean([c for _, _, c in ratios]), h0 / 8000, h1 / 8000, (h1 - h0) / 8000))
    for r, n, c in sorted(ratios)[:3] + sorted(ratios)[-3:]:
        log("   %.3f %.3f %s" % (r, c, n))
    sets.append(("gptq_l%g" % lam, codes))
    np.savez_compressed(a.out + "_l%g.npz" % lam, **codes)
for spec in [x for x in a.subsets.split(";") if x]:
    name, rx = spec.split("=", 1)
    r = re.compile(rx)
    src = sets[1][1]
    sets.append((name, {n: (src[n] if r.search(n) else Q0[n]) for n in Q0}))

# ---- 4. paired evaluation
weights = {name: {n: torch.from_numpy((c[n].astype(np.float64) * S[n][:, None]).astype(np.float32)) for n in c}
           for name, c in sets}
cpu31.bypass_weight_quant(raw)
params = {n: o for n, o, _ in targets}
tot = {name: 0.0 for name, _ in sets}
per = []
ns_tot = 0
with torch.no_grad():
    for docs in batches(edocs):
        mb = make_batch(docs)
        ns = int(mb["loss_mask"].sum())
        row = []
        for name, _ in sets:
            for n, o in params.items():
                o.weight.data.copy_(weights[name][n].view_as(o.weight))
            l = float(raw(**mb, override_window_size=None).item())
            tot[name] += l
            row.append(l)
        per.append((ns, row))
        ns_tot += ns
        log("eval scored %d: base %.5f bits/tok; " % (ns_tot, tot["base"] / ns_tot / math.log(2)) +
            " ".join("%s %+.5f" % (nm, (tot[nm] - tot["base"]) / ns_tot / math.log(2)) for nm, _ in sets[1:]))
        if ns_tot >= a.etokens:
            break
ns = np.array([p[0] for p in per], dtype=np.float64)
L = np.array([p[1] for p in per])
log("FINAL held-out scored %d, base %.5f bits/token (check: first batch base %.4f nats vs latent %.4f)"
    % (ns.sum(), L[:, 0].sum() / ns.sum() / math.log(2), L[0, 0], l_lat))
for k, (name, _) in enumerate(sets[1:], 1):
    d = (L[:, k] - L[:, 0]) / math.log(2)
    m = d.sum() / ns.sum()
    r = d - m * ns
    se = math.sqrt((r ** 2).sum() * len(ns) / (len(ns) - 1)) / ns.sum()
    log("  %-16s delta %+.5f bits/token (stderr %.5f, %d batches)" % (name, m, se, len(ns)))
