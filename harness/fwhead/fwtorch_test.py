#!/usr/bin/env python3
"""fwtorch_test.py <rec> <params> <n> <chunk> <fwrep lpf>: run fwtorch.run_chain (no grad, CPU, float32) on the first n
capture records with the engine head written out explicitly, and compare per-row log p_fw with fwrep --chunk on the
same rows (fwrep's own msd renewal every 16 rows vs fwtorch's per chunk)."""
import math
import sys

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__file__))
import fwtorch  # noqa: E402

rec_p, par_p, n, chunk, lpf_p = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
V, D, K, T = 208, 192, 4, 32
pb = np.fromfile(par_p, np.uint8)
s_un = float(pb[16:20].view(np.float32)[0]); s_dn = pb[20:36].view(np.float32)
plm = torch.from_numpy(pb[36:36 + 4 * D].view(np.float32).copy())
U = torch.from_numpy(pb[36 + 4 * D:36 + 4 * D + 4 * V * D].view(np.float32).reshape(V, D).copy())
R = np.memmap(rec_p, np.uint8, "r").reshape(-1, 2048)[:n]
y = torch.from_numpy(R[:, 4].astype(np.int64))
x = torch.from_numpy(np.ascontiguousarray(R[:, 20:788]).view(np.float32).reshape(n, D).copy())
pr = torch.from_numpy(np.ascontiguousarray(R[:, 788:1620]).view(np.float32).reshape(n, V).copy())
idx = torch.from_numpy(np.ascontiguousarray(R[:, 1620:1876]).view(np.uint16).reshape(n, K, T).astype(np.int64))
code = torch.from_numpy(np.ascontiguousarray(R[:, 1876:2004]).reshape(n, K, T).astype(np.float32))
h = code * torch.from_numpy(s_dn.copy())[None, :, None]
cc = torch.clamp(torch.log(torch.clamp(pr, min=1.17549435e-38)), min=-12.0)
cc = cc - cc.mean(1, keepdim=True)
state = fwtorch.FWState("cpu")
pos = [0]


def head(xn):
    c0 = pos[0]; b = xn.shape[0]; pos[0] += b
    xq = torch.round(torch.clamp(xn / s_un, -128, 127)) * s_un
    z = xq @ U.t()
    w = torch.nn.functional.softplus(xn @ plm + 0.5413248546129181)
    return z, 15 * torch.tanh(z / 15) + w[:, None] * cc[c0:c0 + b]


with torch.no_grad():
    lp, _ = fwtorch.run_chain(state, x, idx, h, y, head, U, chunk=chunk)
ref = np.fromfile(lpf_p, np.float32)[:n]
lp = lp.numpy()
w0 = n // 5
d = lp - ref
print("rows %d chunk %d: CE fwtorch %.6f fwrep %.6f (rows >= 20 %%: %.6f vs %.6f); mean |d ln p| %.2e, max %.2e"
      % (n, chunk, -lp.mean() / math.log(2), -ref.mean() / math.log(2), -lp[w0:].mean() / math.log(2),
         -ref[w0:].mean() / math.log(2), np.abs(d).mean(), np.abs(d).max()))
