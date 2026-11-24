#!/usr/bin/env python3
"""synth46.py <in model.tch> <mixed npz> <out model.tch>  (slot 46, CPU test input only)

A synthetic mixed-precision state from a +-7 QAT state: every weight quantizer whose rows have qmax q != 7 in the npz
gets its row scales multiplied by 7/q rounded to a power of two (q 15 -> x0.5, q 3 -> x2), so its codes span the
wider/narrower grid. Used only to test the export -> NP2 (ENC_INT5W) -> engine path; NOT a trained model.
"""
import sys

import numpy as np
import torch

src, npz, out = sys.argv[1:4]
sd = torch.load(src, map_location="cpu", weights_only=True)
z = np.load(npz)
n = 0
for k in z.files:
    q = float(z[k][0])
    assert (z[k] == q).all(), k
    if q == 7:
        continue
    f = 0.5 if q == 15 else (2.0 if q == 3 else None)
    assert f is not None, (k, q)
    sk = k + ".scale"
    sd[sk] = (sd[sk].float() * f).to(sd[sk].dtype)
    n += 1
torch.save(sd, out)
print("synth46: %d quantizers rescaled -> %s" % (n, out))
