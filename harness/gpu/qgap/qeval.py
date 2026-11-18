#!/usr/bin/env python3
"""qeval.py <cfg.json>: decomposed evaluation of the quantisation of one weight set (slot 04), torchrun, N ranks.

The model is upstream's (rx3a.build_model with the chain config's overrides/arch/ve_sentinel, phase fp32 | qat | bf16)
and the score is upstream's evaluation (rx3a.full_eval: summed nats over every document of the package / scored
positions). What this script adds is control over WHICH quantizers act and HOW their scales are set:

  init        state .tch
  init_kind   "quant": a state of a quantised phase with every quantizer scale (e.g. strict.tch); loaded strictly.
              "float": a bf16-phase state (weights only); loaded non-strictly (only quantizer scales may be missing),
                       then the scales are initialised here (below).
  mixed       optional npz {weight quantizer: qmax per row} (rx3a.install_mixed), e.g. the shipped qrow.npz
  qmax        float init: one per-row grid [-qmax, qmax] for every weight quantizer (default 7 = upstream's int4)
  wscale      float init: "max" (upstream's scaled_max init: max|row| / qmax, no clipping)
                          "mse" (per row, clip ratio c in [cmin, 1] minimising sum (w - Q(w))^2 with bf16 scales)
  wscale_qmax float init: the grid used to CHOOSE the scale (default qmax). E.g. qmax 31 with wscale_qmax 7 = the
              step of a 7-grid but no clamp: the same resolution without clipping (H1 test).
  wscale_mult multiply every weight scale after the choice (step-size sweep: rate-distortion curve at fixed grid)
  act_calib   float init: micro-batches for upstream's activation-scale init (scaled_mean), spread over the package
  wq_off / aq_off  lists of regexes: matching weight / activation quantizers (activation = the batched Quantize
              modules, incl. q/k/v) act as identity in the evaluation. ["."] = all.
  act_scales_from  copy every activation-quantizer scale from this state (e.g. the shipped strict.tch)
  act_compare      report calibrated / reference activation scale per quantizer (reference: a state with scales)
  save_state  write the state dict after initialisation (for reuse / export)
  entropy     (default true) order-0 entropy of the weight codes, overall and per row class (the id7 pools of
              c1_rate_v2: max|q| <=1, <=3, <=7, <=15, >15) -> estimated code bits; clip fraction; zero fraction
  eval_stride evaluate every k-th micro-batch group only (default 1 = every document)

Writes <out>/result.json: {"config", "evals": [{bits_per_tok, nats_per_tok, n_scored, eval_s}], "codes": {...},
"load": {...}}. Deterministic for a fixed config (upstream's evaluation is; checked in slot 05 to 16 digits).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
import types

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3a  # noqa: E402  (sets up the trainer tree)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from pysrc.model import InitializeScales  # noqa: E402
from pysrc.quantization import Quantize  # noqa: E402
from tft import runner as tftrun  # noqa: E402


def weight_quantizers(raw):
    """(quantizer name, module, weight parameter) of every per-row weight quantizer"""
    params = dict(raw.named_parameters())
    out = []
    for name, mod in raw.named_modules():
        if not isinstance(mod, Quantize) or mod.batched:
            continue
        assert name.endswith(".quantize_weight"), name
        w = params[name[: -len(".quantize_weight")] + ".weight"]
        assert w.dim() == 2 and mod.n_blocks == w.shape[0], (name, tuple(w.shape), mod.n_blocks)
        out.append((name, mod, w))
    return out


def act_quantizers(raw):
    return [(n, m) for n, m in raw.named_modules() if isinstance(m, Quantize) and m.batched]


def identity_forward(self, input, initialize_scales_steps, return_ints):
    assert not return_ints
    return input


def switch_off(mods, patterns):
    pats = [re.compile(p) for p in patterns or []]
    off = []
    for name, mod in mods:
        if any(p.search(name) for p in pats):
            mod.forward = types.MethodType(identity_forward, mod)
            off.append(name)
    return off


def qrow_of(mod):
    q = getattr(mod, "qrow", None)
    if q is None:
        return torch.full((mod.n_blocks,), float(mod.quant.qmax), device=mod.scale.device)
    return q.float()


@torch.no_grad()
def init_weight_scales(wqs, mode, sel_qmax, mult, cmin=0.25, ngrid=76):
    """per-row scales from the weights; sel_qmax None -> each row's own qmax"""
    info = {"rows": 0, "zero_rows": 0, "mean_clip_ratio": None}
    ratios = []
    for name, mod, w in wqs:
        wf = w.detach().float()
        q = qrow_of(mod) if sel_qmax is None else torch.full((wf.shape[0],), float(sel_qmax), device=wf.device)
        amax = wf.abs().amax(1)
        zero = amax == 0
        if mode == "max":
            s = amax / q
            c_best = torch.ones_like(s)
        elif mode == "mse":
            best = torch.full_like(amax, float("inf"))
            s = amax / q
            c_best = torch.ones_like(s)
            for c in np.linspace(cmin, 1.0, ngrid):
                sc = (float(c) * amax / q).to(torch.bfloat16).float()
                sc = torch.where(sc == 0, torch.ones_like(sc), sc)
                deq = torch.maximum(torch.minimum((wf / sc[:, None]).round(), q[:, None]), -q[:, None]) * sc[:, None]
                err = (wf - deq).square().sum(1)
                better = err < best
                best = torch.where(better, err, best)
                s = torch.where(better, float(c) * amax / q, s)
                c_best = torch.where(better, torch.full_like(c_best, float(c)), c_best)
        else:
            raise ValueError("wscale " + mode)
        s = s * float(mult)
        s = torch.where(zero, torch.ones_like(s), s)   # all-zero row: any nonzero scale gives code 0 (no 0/0)
        mod.scale.data.copy_(s.reshape(mod.scale.shape).to(mod.scale.dtype))
        info["rows"] += int(s.numel())
        info["zero_rows"] += int(zero.sum())
        ratios.append(c_best[~zero].cpu())
    if ratios:
        info["mean_clip_ratio"] = float(torch.cat(ratios).mean())
    return info


@torch.no_grad()
def calibrate_activations(raw, data, groups, n, rank, world):
    """upstream's scaled_mean init (scale += k * mean|x| / steps per call) over n micro-batches spread over the
    package, weights quantised as configured; ranks split the micro-batches and the scales are summed (= mean)."""
    aqs = [m for _, m in act_quantizers(raw)]
    for m in aqs:
        m.scale.data.zero_()
    idx = np.linspace(0, len(groups) - 1, n).round().astype(int)
    init = InitializeScales(weight_steps=None, activation_steps=n)
    raw.eval()
    for j, gi in enumerate(idx):
        if j % world != rank:
            continue
        mb = data._make_micro_batch(groups[gi])
        raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
            cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None,
            initialize_scales=init)
    if world > 1:
        for m in aqs:
            dist.all_reduce(m.scale.data)
    raw.train()
    return {"micro_batches": int(n), "quantizers": len(aqs)}


@torch.no_grad()
def code_stats(wqs):
    """order-0 entropy of the integer codes of every live row; per id7 class of c1_rate_v2 (pools 1..5)"""
    centers = 63
    hist_all = torch.zeros(centers, dtype=torch.float64)
    hist_pool = torch.zeros((6, centers), dtype=torch.float64)
    n_rows = n_live = 0
    clip = 0
    for name, mod, w in wqs:
        wf = w.detach().float()
        s = mod.scale.detach().reshape(-1).to(torch.bfloat16).float()
        q = qrow_of(mod)
        safe = torch.where(s == 0, torch.ones_like(s), s)
        x = wf / safe[:, None]
        ints = torch.maximum(torch.minimum(x.round(), q[:, None]), -q[:, None])
        ints = torch.where((s == 0)[:, None], torch.zeros_like(ints), ints)
        mx = ints.abs().amax(1)
        live = mx > 0
        n_rows += int(mx.numel())
        n_live += int(live.sum())
        clip += int(((x.abs() > q[:, None] + 0.5) & live[:, None]).sum())
        il = ints[live].long() + 31
        pool = 1 + (mx[live] > 1).long() + (mx[live] > 3).long() + (mx[live] > 7).long() + (mx[live] > 15).long()
        hist_all += torch.bincount(il.flatten(), minlength=centers).double().cpu()
        for p in range(1, 6):
            sel = pool == p
            if sel.any():
                hist_pool[p] += torch.bincount(il[sel].flatten(), minlength=centers).double().cpu()

    def H(h):
        t = h.sum()
        if t == 0:
            return 0.0, 0
        p = h[h > 0] / t
        return float(-(p * p.log2()).sum()), int(t)

    h_all, n_all = H(hist_all)
    pools = {}
    bits = 0.0
    for p in range(1, 6):
        hp, n_p = H(hist_pool[p])
        if n_p:
            pools[str(p)] = {"n": n_p, "H": hp}
            bits += hp * n_p
    return {"n_codes": n_all, "H_all_bits": h_all, "code_bits_pooled": bits, "code_MB_pooled": bits / 8e6,
            "bits_per_weight_pooled": bits / max(n_all, 1), "pools": pools, "rows": n_rows, "live_rows": n_live,
            "frac_zero": float(hist_all[31] / max(n_all, 1)), "clip_frac": clip / max(n_all, 1),
            "hist": {str(i - 31): int(v) for i, v in enumerate(hist_all.tolist()) if v}}


def main():
    cfgj = json.load(open(sys.argv[1]))
    dist.init_process_group(backend="nccl")
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    main_p = rank == 0
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    out = cfgj["out"]
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(int(cfgj.get("seed", 1)) * 1000 + rank)
    phase = cfgj["phase"]
    kind = cfgj.get("init_kind", "quant")
    raw, cfg = rx3a.build_model(cfgj, phase, device, main_p)
    res = {"name": cfgj.get("name"), "config": cfgj, "world": world, "evals": []}

    # ---- load
    sd = torch.load(cfgj["init"], map_location=device, weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.endswith(".qrow")}
    r = raw.load_state_dict(sd, strict=(kind == "quant"))
    bad_missing = [k for k in r.missing_keys if not re.search(r"\.quantize_\w+\.scale$", k)]
    assert not bad_missing and not r.unexpected_keys, (bad_missing[:5], r.unexpected_keys[:5])
    res["load"] = {"init": cfgj["init"], "kind": kind, "missing_scales": len(r.missing_keys)}
    if kind == "quant":
        assert not r.missing_keys
    if phase == "bf16":
        assert kind == "float", "bf16 phase has no quantizers"

    data = tftrun.make_data_loader(1, device, rank, world)
    groups = list(data._iter_micro_batch_articles(range(data.n_articles), drop_last=False))

    # ---- grids and scales
    wqs = weight_quantizers(raw) if phase != "bf16" else []
    if cfgj.get("mixed") and wqs:
        rx3a.install_mixed(raw, cfgj["mixed"], main_p)
    elif cfgj.get("qmax") and wqs:
        path = os.path.join(out, "_qmax%d.npz" % int(cfgj["qmax"]))
        if main_p:
            np.savez(path, **{n: np.full(m.n_blocks, int(cfgj["qmax"]), np.int32) for n, m, _ in wqs})
        dist.barrier()
        rx3a.install_mixed(raw, path, main_p)
        dist.barrier()
        if main_p:
            os.remove(path)
    if kind == "float" and wqs:
        sel = cfgj.get("wscale_qmax")
        res["wscale"] = init_weight_scales(wqs, cfgj.get("wscale", "max"), None if sel is None else int(sel),
                                           float(cfgj.get("wscale_mult", 1.0)))
    elif cfgj.get("wscale_mult") and wqs:
        for _, mod, _ in wqs:
            mod.scale.data.mul_(float(cfgj["wscale_mult"]))
    off_w = switch_off([(n, m) for n, m, _ in wqs], cfgj.get("wq_off"))
    aqs = act_quantizers(raw)
    off_a = switch_off(aqs, cfgj.get("aq_off"))
    res["off"] = {"weight": len(off_w), "weight_total": len(wqs), "act": len(off_a), "act_total": len(aqs),
                  "act_names": off_a if len(off_a) < len(aqs) else ["(all)"]}
    if cfgj.get("act_scales_from"):
        # activation scales of another (quantised-phase) state, e.g. the shipped learned ones
        src = torch.load(cfgj["act_scales_from"], map_location=device, weights_only=True)
        for n_, m_ in aqs:
            m_.scale.data.copy_(src[n_ + ".scale"].reshape(m_.scale.shape))
        res["act_scales_from"] = cfgj["act_scales_from"]
    elif kind == "float" and len(off_a) < len(aqs):
        n = int(cfgj.get("act_calib", 64))
        t0 = time.time()
        res["act_calib"] = calibrate_activations(raw, data, groups, n, rank, world)
        res["act_calib"]["s"] = time.time() - t0
    if cfgj.get("act_compare"):
        # calibrated / reference activation scale, per quantizer (median over its blocks)
        ref = torch.load(cfgj["act_compare"], map_location=device, weights_only=True)
        rat = {n_: float((m_.scale.detach().float().reshape(-1) / ref[n_ + ".scale"].float().reshape(-1)).median())
               for n_, m_ in aqs}
        v = np.array(list(rat.values()))
        res["act_compare"] = {"ref": cfgj["act_compare"], "median": float(np.median(v)), "min": float(v.min()),
                              "max": float(v.max()), "per_quantizer": rat}
    if main_p and wqs and cfgj.get("entropy", True):
        res["codes"] = code_stats(wqs)
    if main_p and cfgj.get("save_state"):
        torch.save(raw.state_dict(), cfgj["save_state"])
    if main_p:
        print("QEVAL setup", json.dumps({k: res[k] for k in ("load", "off") if k in res}), flush=True)

    # ---- evaluation (rx3a.full_eval, optionally on a stride of the micro-batch groups)
    k = int(cfgj.get("eval_stride", 1))
    if k > 1:
        sub = groups[::k]
        data = types.SimpleNamespace(n_articles=0, _make_micro_batch=data._make_micro_batch,
                                     _iter_micro_batch_articles=lambda _r, drop_last=False, _s=sub: iter(_s))
    t0 = time.time()
    e = rx3a.full_eval(raw, data, rank, world, device)
    e.update(eval_s=time.time() - t0, eval_stride=k, tag="final")
    res["evals"].append(e)
    if main_p:
        print("EVAL", json.dumps(e), flush=True)
        json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
