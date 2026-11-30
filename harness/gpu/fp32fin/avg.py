#!/usr/bin/env python3
"""avg.py <out.tch> <w15>,<w16>,... <milestone model.tch> ...: weighted average of quantised-phase states (slot 40, arm a).

Every floating tensor (latent weights, weight-quantizer row scales, activation-quantizer scales, non-quantised
parameters) is averaged with the given weights (normalised); .qrow buffers and non-float tensors are taken from the
LAST state. The deployed codes are re-derived from the averaged latents and scales by the usual rounding
(clamp(round(w / bf16(s)), +-qrow)) wherever the state is used (qeval strict eval, export): "average, re-round once".
"""
import sys

import torch

out, ws, files = sys.argv[1], [float(x) for x in sys.argv[2].split(",")], sys.argv[3:]
assert len(ws) == len(files), (ws, files)
tot = sum(ws)
sds = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
avg = {}
for k, v in sds[-1].items():
    if v.dtype.is_floating_point and not k.endswith(".qrow"):
        acc = torch.zeros_like(v, dtype=torch.float64)
        for w, sd in zip(ws, sds):
            acc += (w / tot) * sd[k].double()
        avg[k] = acc.to(v.dtype)
    else:
        avg[k] = v.clone()
torch.save(avg, out)
print("wrote", out, "from", len(files), "states, weights", [round(w / tot, 4) for w in ws])
