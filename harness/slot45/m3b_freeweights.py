#!/usr/bin/env python3
"""Slot 45 M3b: free-weights scaling bound (paper; data from slots 04, 28, 33). Standard library only."""
import math

NTOK, S_SLOPE = 487_298_491, 0.765
N = 9_285_596
MB_PER_BIT = S_SLOPE * NTOK / 8 / 1e6           # MB of S per bit/token of transformer CE
print("1 bit/token of CE = %.2f MB of S (s = %.3f)" % (MB_PER_BIT, S_SLOPE))
# slope beta = -dCE/dlnN, bits/token per e-fold of parameters
betas = {
    "tie e28 raw (slot 28)": 0.124,
    "tie e28 x1.19 credit (slot 28)": 0.168,
    "MLP x1.5 fine-tune e16, full (slot 33 C1: -0.0205 at +34 % params)": 0.0205 / math.log(1 + 3_145_728 / N),
    "MLP x1.5 from scratch, ladder ln-N extrapolation (slot 33: -0.029)": 0.029 / math.log(1 + 3_145_728 / N),
    "break-even today (slot 28, growth)": 0.162,
}
print("\n| source | beta | dCE x1.5 | dS x1.5 free MB | dCE x2 | dS x2 free MB | b* x1.5 bits/w | b* x2 bits/w |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for k, b in betas.items():
    out = []
    for f in (1.5, 2.0):
        dce = b * math.log(f)
        dN = (f - 1) * N
        ds = dce * MB_PER_BIT
        bstar = S_SLOPE * dce * NTOK / (2 * dN)       # bits/weight at which two copies of dN weights cost dS
        out.append((dce, ds, bstar))
    print("| %s | %.3f | -%.4f | -%.2f | -%.4f | -%.2f | %.2f | %.2f |" % (
        k, b, out[0][0], out[0][1], out[1][0], out[1][1], out[0][2], out[1][2]))
print("\ntoday's container: 3,483,102 B = %.2f bits/weight (p2l2x20)" % (3_483_102 * 8 / N))
gap = 1.4137141 - 1.344953
print("quantisation gap p2l2x20 strict - parent2 bf16 = %.4f bits/token = %.2f MB of S if precision were free" % (gap, gap * MB_PER_BIT))
