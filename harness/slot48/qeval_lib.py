"""Helpers of slot 04's qeval.py (exp/04-qgap harness/gpu/qgap/qeval.py), copied verbatim for slot 45."""
import types

import numpy as np
import torch
from pysrc.quantization import Quantize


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


