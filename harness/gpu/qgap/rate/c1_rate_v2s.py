# Slot 04 (exp/04-qgap): c1_rate_v2 + the size gradient on the per-row SCALES as well as on the weights.
# GPL-3.0 (derived from cmix-neif-2.0 training/tf/3_train/tree/c1_rate_v2.py).
"""c1_rate_v2s: upstream's C1 size term (c1_rate_v2), unchanged in value and in its weight gradient, plus

    d rate / d s_r = sum_j (d rate / d x_rj) * d x_rj / d s_r = - sum_j g_rj * w_rj / s_r      (x = w / s, g = d rate / d w)

added (times the same coefficient) to the gradient of each weight quantizer's row scale. Why: in upstream's QAT the
scales learn from the task loss only (LSQ), so the size term can lower the entropy only by moving weights between
codes; the shipped codes show the workaround (|q| = 1 and 3 almost empty: weights pushed to even codes, an effective
step of 2s in the bulk). A post-training screen on our parent (slot 04, ptq-a) found that allocating the step per
tensor by Fisher information beats per-row MSE steps by 0.07 bits/token at 3.5 bits/weight. With this term the
scales see the price of bits, so QAT can make that allocation itself. Same setup/state_dict as c1_rate_v2 (topology,
pools, tau); `rate_term.scale_grad` (default true) switches the new part; `rate_term.scale_grad_lsq_norm` (default
true) applies fakequant's LSQ gradient scale 1/sqrt(numel*qmax) to it, as to the task gradient of the scale.
"""
import torch

import c1_rate_v2 as base
from c1_rate_v2 import gradient_coefficient, load_state_dict, setup, snapshot_export_topology, state_dict  # noqa: F401

IMPLEMENTATION_SHA256 = base.IMPLEMENTATION_SHA256   # rate.json compatibility: the value function is upstream's


@torch.no_grad()
def add_grad(raw_model, lam, step, *, grad_normalizer=None):
    helper, rc = raw_model._v5_c1_rate
    if float(lam) == 0:
        return {'applied': 0, 'gradient_coefficient': 0.}
    normalizer = grad_normalizer if grad_normalizer is not None else rc.get('grad_normalizer')
    coefficient = gradient_coefficient(lam, rc['lambda_units'], normalizer)
    if coefficient == 0:
        return {'applied': 0, 'gradient_coefficient': 0.}
    rate, gradients = helper.value_and_gradients()
    do_scale = bool(rc.get('scale_grad', True))
    sg_norm = 0.0
    for spec, gradient, (_, _, _, participates) in zip(helper.specs, gradients, helper.layout):
        if not participates:
            continue
        if spec.weight.requires_grad:
            if spec.weight.grad is None:
                spec.weight.grad = gradient.mul(coefficient)
            else:
                spec.weight.grad.add_(gradient, alpha=coefficient)
        if do_scale and spec.scale.requires_grad:
            s = spec.scale.detach().reshape(-1).to(torch.bfloat16).to(gradient.dtype)
            s = torch.where(s == 0, torch.ones_like(s), s)
            gs = -(gradient * spec.weight.detach().to(gradient.dtype)).sum(1) / s   # rows excluded by the topology have g = 0
            # the LSQ normalisation fakequant applies to the task gradient of the same scale (FusedRowQuant.backward:
            # / sqrt(numel(W) * qmax_row)); without it the size term outweighs the task term on the scales by ~10^3
            # (arms sg025/sg05/sg1 collapsed to 0.3-0.4 MB of codes within one epoch, 2026-11-20)
            if rc.get('scale_grad_lsq_norm', True):
                q = spec.qmax.reshape(-1).to(gradient.device, gradient.dtype)
                gs = gs / torch.sqrt(spec.weight.numel() * q)
            gs = gs.reshape(spec.scale.shape).to(spec.scale.dtype) * coefficient
            sg_norm += float(gs.square().sum())
            if spec.scale.grad is None:
                spec.scale.grad = gs
            else:
                spec.scale.grad.add_(gs)
    return {'applied': 1, 'rate_bits': rate.item(),
            'weight_symbol_entropy_proxy_B': rate.item() / 8,
            'gradient_coefficient': coefficient,
            'included_weights': helper.included_weights,
            'scale_grad_norm': sg_norm ** 0.5}
