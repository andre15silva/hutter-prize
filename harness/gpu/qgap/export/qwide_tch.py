#!/usr/bin/env python3
"""qwide_tch.py <in.tch> <in qrow.npz> <out.tch> <out qrow.npz> [<module> [<row>]]

The |q| > 7 test on the trainer side: one weight row keeps its float values, its scale is halved (exact for a
bf16-valued scale) and its qmax set to 15, so the exporter produces codes 2q in -14..14.
Default module blocks.0.mlp.up, the first row with max |w / s| = 7."""
import sys

import numpy as np
import torch

src, npz, dst, npz_out = sys.argv[1:5]
mod = sys.argv[5] if len(sys.argv) > 5 else "blocks.0.mlp.up"
sd = torch.load(src, map_location="cpu", weights_only=True)
z = {k: np.load(npz)[k].copy() for k in np.load(npz).files}
w, s = sd[mod + ".weight"], sd[mod + ".quantize_weight.scale"].clone()
q = (w / s.unsqueeze(-1)).round()
row = int(sys.argv[6]) if len(sys.argv) > 6 else int(torch.nonzero(q.abs().amax(1) == 7)[0])
s[row] = s[row] / 2
assert float(s[row].to(torch.bfloat16).float()) == float(s[row])
sd[mod + ".quantize_weight.scale"] = s
z[mod + ".quantize_weight"][row] = 15.0
if mod + ".quantize_weight.qrow" in sd:
    sd[mod + ".quantize_weight.qrow"] = torch.from_numpy(z[mod + ".quantize_weight"].copy())
torch.save(sd, dst)
np.savez(npz_out, **z)
print("qwide_tch: %s row %d: scale halved, qmax 15, expected codes %s..%s" % (
    mod, row, int((w[row] / s[row]).round().min()), int((w[row] / s[row]).round().max())))
