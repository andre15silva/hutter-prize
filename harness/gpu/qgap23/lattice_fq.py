"""lattice_fq.py (slot 23): D4-lattice fake quantisation of the per-row weight quantizers for QAT (rx7r).

Each per-row 2-D weight quantizer (rx3.install_mixed, `qrow` buffer) gets a forward that maps the row to
    y = s * D4box(w / s),   s = bf16(scale) as in rx3.PerRowQuantize,
where D4box = a valid point of D4 = {z in Z^4: sum even} inside the box [lo, hi]^4 (groups of 4 consecutive weights
along d_in): round, then fix the parity by moving the coordinate with the largest rounding error one step the other
way (toward the box if the natural direction leaves it). Default box [-7, 7] = the shipped range, so kernels, the C1
size term's grids and the NP2 writer's range are unchanged; the decoder only needs the parity of each 4-group
(the container saves the last coordinate's parity: ~0.25 bit per weight against the scalar coding of the same codes).

Backward (LSQ, as rx3.PerRowQuantize / fakequant.FusedRowQuant): grad_w = g * inside (lo <= w/s <= hi);
scale term = g * (z - w/s) inside, g * lo / g * hi outside; summed per row and divided by sqrt(numel * qrow).

install(raw, lo, hi, rescale, verbose): replaces the forward of every per-row 2-D weight quantizer (after
fakequant.install, so it overrides the fused scalar path; activation quantizers are untouched). rescale=True multiplies
the weight scales once by 2^-1/4 (equal point density to the scalar grid at the same scale: QAT start state only).
bake_state_dict(sd, lo, hi): latent weights -> lattice reconstruction s*z (for strict evaluation with the scalar
quantizer, which then reproduces z exactly) + integer codes.
"""
from __future__ import annotations

import math
import types

import torch

D4_RESCALE = 2.0 ** -0.25


def d4box(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """x: (..., 4) -> nearest-ish D4 point in [lo, hi]^4 (exactly nearest when the box does not bind)"""
    xc = x.clamp(lo, hi)
    f = xc.round()
    odd = (f.sum(-1) % 2) != 0
    err = xc - f
    i = err.abs().argmax(-1, keepdim=True)
    e = err.gather(-1, i)
    step = torch.where(e >= 0, torch.ones_like(e), -torch.ones_like(e))
    fi = f.gather(-1, i)
    cand = fi + step
    cand = torch.where((cand > hi) | (cand < lo), fi - step, cand)
    fixed = f.scatter(-1, i, cand)
    return torch.where(odd.unsqueeze(-1), fixed, f)


class LatticeRowQuant(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, flat_scale, qrow, lo, hi):
        M, C = w.shape
        s = flat_scale.to(torch.bfloat16).float().view(M, 1)
        x = w.float() / s
        z = d4box(x.view(M, C // 4, 4), lo, hi).view(M, C)
        ctx.save_for_backward(x, z, qrow)
        ctx.lohi = (lo, hi)
        return (s * z).to(w.dtype)

    @staticmethod
    def backward(ctx, g):
        x, z, qrow = ctx.saved_tensors
        lo, hi = ctx.lohi
        gf = g.float()
        small, big = x < lo, x > hi
        inside = ~(small | big)
        gx = gf * inside
        term = torch.where(inside, z - x, torch.where(small, torch.full_like(x, lo), torch.full_like(x, hi)))
        gs = (gf * term).sum(1) / torch.sqrt(x.numel() * qrow.float())
        return gx.to(g.dtype), gs.to(g.dtype), None, None, None


def _is_row_quant(mod) -> bool:
    return hasattr(mod, "qrow") and hasattr(mod, "size") and len(mod.size) == 2 and not mod.batched \
        and mod.quant.block_size == mod.size[-1] and mod.size[-1] % 4 == 0


def install(raw_model, lo: float = -7.0, hi: float = 7.0, rescale: bool = False, verbose: bool = False):
    from pysrc.quantization import Quantize
    n = 0
    for name, mod in raw_model.named_modules():
        if not isinstance(mod, Quantize) or not _is_row_quant(mod):
            continue
        orig = mod.forward

        def fwd(self, input, initialize_scales_steps, return_ints, _orig=orig):
            if initialize_scales_steps is not None:
                return _orig(input, initialize_scales_steps, return_ints)
            if return_ints:
                with torch.no_grad():
                    s = self.scale.view(-1).to(torch.bfloat16).float().view(-1, 1)
                    x = input.float() / s
                    M, C = x.shape
                    return d4box(x.view(M, C // 4, 4), lo, hi).view(M, C).to(torch.int64)
            assert input.shape == self.size
            return LatticeRowQuant.apply(input, self.scale.view(-1), self.qrow, float(lo), float(hi))

        mod.forward = types.MethodType(fwd, mod)
        if rescale:
            with torch.no_grad():
                mod.scale.mul_(D4_RESCALE)
        n += 1
    if verbose:
        print("lattice_fq: D4 box [%g, %g] on %d per-row weight quantizers%s" % (lo, hi, n, ", scales x 2^-1/4" if rescale else ""),
              flush=True)
    return n


def bake_state_dict(sd: dict, lo: float = -7.0, hi: float = 7.0, names=None):
    """returns (new_sd, codes {weight_name: int tensor}) with every quantised weight replaced by s * D4box(w/s)"""
    out = dict(sd)
    codes = {}
    for k in sd:
        if not k.endswith(".quantize_weight.scale"):
            continue
        wname = k[: -len(".quantize_weight.scale")] + ".weight"
        if wname not in sd or (names is not None and wname not in names):
            continue
        w = sd[wname]
        if w.dim() != 2 or w.shape[1] % 4:
            continue
        s = sd[k].reshape(-1).to(torch.bfloat16).float().view(-1, 1)
        x = w.float() / s
        M, C = x.shape
        z = d4box(x.view(M, C // 4, 4), lo, hi).view(M, C)
        out[wname] = (s * z).to(w.dtype)
        codes[wname] = z.to(torch.int64)
    return out, codes


def d4_code_bits(z: torch.Tensor) -> float:
    """static order-0 code of D4 groups (last coordinate given the parity): same estimator as slot 23's CPU RD study"""
    import numpy as np
    ints = z.reshape(-1, 4).cpu().numpy()
    v = ints.ravel()
    lo = v.min()
    cnt = np.bincount(v - lo).astype(np.float64)
    p = cnt / cnt.sum()
    vals = np.arange(len(p)) + lo
    lp = np.log2(np.maximum(p, 1e-300))
    idx = ints - lo
    bits = -lp[idx[:, :-1]].sum()
    par = ints[:, :-1].sum(1) % 2
    pe = p[(vals % 2) == 0].sum()
    bits += -(lp[idx[:, -1]] - np.log2(np.where(par == 0, pe, 1.0 - pe))).sum()
    return float(bits)


def scalar_code_bits(z: torch.Tensor) -> float:
    _, c = torch.unique(z, return_counts=True)
    p = c.double() / c.sum()
    return float(-(p * p.log2()).sum()) * z.numel()
