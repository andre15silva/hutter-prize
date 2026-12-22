#!/usr/bin/env python3
"""dbg98.py: why does a float-exact gauge change the loss? compare gate outputs and losses of noact vs upiv_float_noact"""
import json, math, os, sys
import numpy as np, torch
sys.argv = [sys.argv[0], "--phase", "eval"] + sys.argv[1:]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "stats98.py")).read()
cut = src.index("tot = {v: 0.0 for v in names}")
exec(compile(src[:cut], "stats98_head", "exec"))
mb = make_batch(first_docs)
cap = {}
def mk(n):
    def h(mod, inp, out):
        cap[n] = out.detach().clone()
    return h
hs = [m.register_forward_hook(mk(n)) for n, m in gates]
res = {}
outs = {}
for v in ["noact", "noact", "upiv_float_noact", "dpiv_float", "base", "upiv_float"]:
    set_variant(v)
    with torch.no_grad():
        l = float(raw(**mb, override_window_size=None).item())
    outs.setdefault(v, []).append({n: t for n, t in cap.items()})
    log("%s loss %.6f" % (v, l))
a0, b0 = outs["noact"][0], outs["upiv_float_noact"][0]
for n in GN[:4] + GN[-2:]:
    d = (a0[n] - b0[n]).abs().max().item(); s = a0[n].abs().max().item()
    log("gate %s: max|out| %.4g, max|diff| noact vs upiv_float_noact %.3g" % (n, s, d))
# direct module check on a random input
n, m = gates[0]
x = torch.randn(1000, 192)
for v in ["noact", "upiv_float_noact"]:
    set_variant(v)
    with torch.no_grad():
        y = m(x, initialize_scales=cpu31.PM.InitializeScales(weight_steps=None, activation_steps=None) if hasattr(cpu31.PM, "InitializeScales") else None)
    log(v, "direct", float(y.abs().sum()))
    log(" up.weight[0,:4]", m.up.weight[0, :4].tolist(), "qw fwd", m.up.quantize_weight.forward)
