#!/usr/bin/env python3
"""qptq.py <cfg.json>: post-training quantiser screen (slot 04, "change the quantiser"), torchrun, 1 rank.

For one float parent (bf16-phase state) and a list of quantiser schemes x rate points, quantise every weight matrix that
the deployed model quantises (the 155 per-row quantizers of strict.tch: q/k/v/o, gates, MLP, embeddings, prior and
unembedding), evaluate the bf16 model with the de-quantised weights (activations NOT quantised: this isolates the weight
quantiser) and record the code rate. Output: one JSON line per point in <out>.jsonl:
  {scheme, param, bits_per_tok, n_scored, rate_bits (sum over tensors of n_t * H0(codes_t)), bits_per_weight, ...}
Rate = order-0 entropy of the integer / index codes per tensor (what an adaptive per-tensor coder approaches; the real
NP2 bytes differ by ~1-2 % but consistently across arms of one scheme), plus 16 bits per row scale and, for codebook
schemes, 16 bits per codebook entry. It is the SAME accounting for every scheme, so the ranking at matched rate is fair.

Schemes (all per-row; codes are integers on a grid with step d_r, clamped to [-Q, Q], or codebook indices):
  urow   d_r = m * s_mse_r (per-row MSE-optimal step of the +-7 grid, scaled by m); Q = 7 (deployable) or 31 (no clamp)
  frow   d_r = c / sqrt(mean Fisher of row r)          (high-rate optimum of a Fisher-weighted squared error)
  ften   d_r = c / sqrt(mean Fisher of the tensor)
  ften7nc  ften, but d_r >= max|w_r| / Q (no clipping; deployable at Q = 7)
  ftrow  d_r = c * s_mse_r / (mean Fisher of the tensor / global mean)^(a/2)   (tensor allocation on the row shape)
  fmix   d_r = c * sqrt(s_mse_r) / (mean Fisher_r)^(1/4) (geometric mean of urow and frow)
  ecsq   per tensor, a Fisher-weighted entropy-constrained Lloyd codebook of K levels on w / rms_r (non-uniform levels;
         needs a LUT in the engine); lam = rate price
Fisher = sum over n_micro micro-batches (<= P positions, whole documents) of the squared gradient of the summed nats.
cfg keys: init, out, overrides/arch/ve_sentinel (chain config), n_micro (64), positions (32768), eval_stride (2),
points: [[scheme, {params}], ...]
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import types

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3a  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from tft import runner as tftrun  # noqa: E402


def short_groups(data, P, n):
    """n groups of whole documents with <= P positions (slot 05 fisher_units.py, same rule)"""
    order = np.random.default_rng(0).permutation(data.n_articles)
    zl = getattr(data, "zeilen", None)

    def length(a):
        if zl is not None:
            return len(zl(int(a))[0])
        st = data._article_starts
        return int(st[a + 1] - st[a] - 1)

    groups = []
    for s0 in np.linspace(0, len(order) - 1, n).round().astype(int):
        cur, used, k = [], 0, int(s0)
        while k < len(order) and len(cur) < 512:
            L = length(order[k])
            k += 1
            if L <= 0 or L > P:
                continue
            if used + L > P:
                break
            cur.append(int(order[k - 1]))
            used += L
        if cur:
            groups.append(cur)
    return groups


def shorten(mb, P):
    cu = [int(x) for x in mb.cumulative_sequence_lengths[0].tolist()]
    cu = [x for x in cu if x < P] + [P]
    return types.SimpleNamespace(
        input_tokens=mb.input_tokens[:, :P].contiguous(), output_tokens=mb.output_tokens[:, :P].contiguous(),
        loss_mask=mb.loss_mask[:, :P].contiguous(), priors=mb.priors[:, :P].contiguous(),
        cumulative_sequence_lengths=torch.tensor([cu], dtype=torch.int32, device=mb.input_tokens.device))


def H0(sym):
    """order-0 entropy (bits/symbol) of an integer tensor"""
    _, c = torch.unique(sym, return_counts=True)
    p = c.double() / c.sum()
    return float(-(p * p.log2()).sum())


def mse_step(w, q=7, ngrid=60, cmin=0.3):
    """per-row MSE-optimal step of the [-q, q] grid (clip ratio search), bf16-rounded"""
    amax = w.abs().amax(1)
    best = torch.full_like(amax, float("inf"))
    step = (amax / q).clone()
    for c in np.linspace(cmin, 1.0, ngrid):
        s = (float(c) * amax / q).to(torch.bfloat16).float()
        s = torch.where(s == 0, torch.ones_like(s), s)
        e = (w - (w / s[:, None]).round().clamp(-q, q) * s[:, None]).square().sum(1)
        b = e < best
        best = torch.where(b, e, best)
        step = torch.where(b, s, step)
    return step


def grid_quant(w, step, Q):
    s = step.to(torch.bfloat16).float()
    s = torch.where((s == 0) | ~torch.isfinite(s), torch.full_like(s, 1e30), s)
    q = (w / s[:, None]).round().clamp(-Q, Q)
    return q * s[:, None], q.long()


def ecsq(w, F, K, lam, iters=12):
    """Fisher-weighted entropy-constrained scalar quantiser, one codebook per tensor on x = w / rms_row"""
    rms = w.square().mean(1).sqrt().clamp_min(1e-30)
    x = w / rms[:, None]
    wt = F * rms[:, None].square()                      # distortion weight of x
    wt = wt / wt.mean().clamp_min(1e-30)
    c = torch.linspace(-3.0, 3.0, K, device=w.device)
    p = torch.full((K,), 1.0 / K, device=w.device)
    xf, wf = x.flatten(), wt.flatten()
    for _ in range(iters):
        cost = wf[:, None] * (xf[:, None] - c[None, :]).square() + lam * (-(p.clamp_min(1e-12)).log2())[None, :]
        a = cost.argmin(1)
        cnt = torch.bincount(a, minlength=K).float()
        sw = torch.bincount(a, weights=wf, minlength=K)
        sx = torch.bincount(a, weights=wf * xf, minlength=K)
        c = torch.where(sw > 0, sx / sw.clamp_min(1e-30), c)
        p = cnt / cnt.sum()
    cost = wf[:, None] * (xf[:, None] - c[None, :]).square() + lam * (-(p.clamp_min(1e-12)).log2())[None, :]
    a = cost.argmin(1)
    deq = (c[a].view_as(w) * rms[:, None])
    return deq, a.view_as(w), int((torch.bincount(a, minlength=K) > 0).sum())


def main():
    cfgj = json.load(open(sys.argv[1]))
    dist.init_process_group(backend="nccl")
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    torch.manual_seed(1)
    raw, cfg = rx3a.build_model(cfgj, "bf16", dev, True)
    sd = torch.load(cfgj["init"], map_location=dev, weights_only=True)
    raw.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".qrow")}, strict=True)
    ref = torch.load(os.path.join(os.environ["HP_TRAIN"], "state/neif2-shipped/strict.tch"), map_location="cpu", weights_only=True)
    names = sorted(k[: -len(".quantize_weight.scale")] + ".weight" for k in ref if k.endswith(".quantize_weight.scale"))
    params = dict(raw.named_parameters())
    names = [n for n in names if n in params]
    orig = {n: params[n].detach().clone() for n in names}
    out = cfgj["out"]
    data = tftrun.make_data_loader(1, dev, 0, 1)
    allg = list(data._iter_micro_batch_articles(range(data.n_articles), drop_last=False))
    k = int(cfgj.get("eval_stride", 2))
    sub = allg[::k]
    edata = types.SimpleNamespace(n_articles=0, _make_micro_batch=data._make_micro_batch,
                                  _iter_micro_batch_articles=lambda _r, drop_last=False, _s=sub: iter(_s))

    # ---- Fisher (diagonal, empirical) of every quantised weight
    fpath = cfgj.get("fisher_cache") or out + ".fisher.pt"
    if os.path.exists(fpath):
        F = torch.load(fpath, map_location=dev)
    else:
        P = int(cfgj.get("positions", 32768))
        groups = short_groups(data, P, int(cfgj.get("n_micro", 64)))
        F = {n: torch.zeros_like(orig[n], dtype=torch.float32) for n in names}
        raw.train()
        t0 = time.time()
        for g in groups:
            mb = shorten(data._make_micro_batch(g), P)
            raw.zero_grad(set_to_none=True)
            loss = raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                       output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                       override_window_size=None)
            loss.backward()
            with torch.no_grad():
                for n in names:
                    if params[n].grad is not None:
                        F[n].add_(params[n].grad.float().square())
        raw.zero_grad(set_to_none=True)
        torch.save(F, fpath)
        print("FISHER %d micro-batches in %.0f s" % (len(groups), time.time() - t0), flush=True)
    nW = sum(orig[n].numel() for n in names)
    nR = sum(orig[n].shape[0] for n in names)
    smse = {n: mse_step(orig[n].float()) for n in names}
    Fr = {n: F[n].mean(1) for n in names}
    Ft = {n: F[n].mean() for n in names}
    Fall = sum(float(F[n].sum()) for n in names) / nW

    def apply(scheme, p):
        bits = 16.0 * nR
        extra = {}
        used = 0
        with torch.no_grad():
            for n in names:
                w = orig[n].float()
                Q = int(p.get("Q", 7))
                if scheme == "urow":
                    deq, sym = grid_quant(w, smse[n] * p["m"], Q)
                elif scheme == "frow":
                    deq, sym = grid_quant(w, p["c"] / (Fr[n] / Fall).clamp_min(1e-12).sqrt() * smse_ref, Q)
                elif scheme == "ften":
                    deq, sym = grid_quant(w, torch.full_like(smse[n], p["c"] * smse_ref / math.sqrt(max(float(Ft[n]) / Fall, 1e-12))), Q)
                elif scheme == "ften7nc":
                    # per-tensor Fisher step, but never below max|row|/Q: no clipping on the +-Q grid (deployable at Q=7)
                    st = torch.full_like(smse[n], p["c"] * smse_ref / math.sqrt(max(float(Ft[n]) / Fall, 1e-12)))
                    st = torch.maximum(st, w.abs().amax(1) / Q)
                    deq, sym = grid_quant(w, st, Q)
                elif scheme == "ftrow":
                    # row-relative MSE step times a per-tensor Fisher factor (tensor allocation on top of row shape)
                    deq, sym = grid_quant(w, p["c"] * smse[n] / math.sqrt(max(float(Ft[n]) / Fall, 1e-12)) ** p.get("a", 1.0), Q)
                elif scheme == "fmix":
                    st = p["c"] * (smse[n] * smse_ref).sqrt() / ((Fr[n] / Fall).clamp_min(1e-12)) ** 0.25
                    deq, sym = grid_quant(w, st, Q)
                elif scheme == "ecsq":
                    deq, sym, u = ecsq(w, F[n] / Fall, int(p.get("K", 16)), float(p["lam"]))
                    bits += 16.0 * int(p.get("K", 16))
                    used += u
                else:
                    raise ValueError(scheme)
                bits += sym.numel() * H0(sym)
                params[n].data.copy_(deq.to(params[n].dtype))
        if scheme == "ecsq":
            extra["levels_used_mean"] = used / len(names)
        return bits, extra

    global smse_ref
    smse_ref = float(torch.cat([smse[n] for n in names]).median())
    f = open(out + ".jsonl", "a")
    for scheme, p in [("float", {})] + [tuple(x) for x in cfgj["points"]]:
        t0 = time.time()
        if scheme == "float":
            bits, extra = 0.0, {}
        else:
            bits, extra = apply(scheme, p)
        e = rx3a.full_eval(raw, edata, 0, 1, dev)
        rec = dict(scheme=scheme, param=p, bits_per_tok=e["bits_per_tok"], n_scored=e["n_scored"], rate_bits=bits,
                   bits_per_weight=bits / nW, code_MB=bits / 8e6, n_weights=nW, eval_stride=k, s=time.time() - t0, **extra)
        f.write(json.dumps(rec) + "\n")
        f.flush()
        print("POINT", json.dumps(rec), flush=True)
        with torch.no_grad():
            for n in names:
                params[n].data.copy_(orig[n])
    f.close()
    dist.destroy_process_group()


smse_ref = 1.0

if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
