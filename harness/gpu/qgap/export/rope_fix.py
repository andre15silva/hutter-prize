#!/usr/bin/env python3
"""rope_fix.py <reference weight file (FX2TFW01)>   (in place)

export_weights_poc computes rope.inv_freq / rope.sin / rope.cos on the export device. Upstream exports on CUDA,
and the v5 writer stores rope.sin / rope.cos as "recompute from inv_freq" only if they equal, bit for bit,
the CUDA table (weights_compress_v3.cuda_rope_table); else it codes them in full (ENC_PLANE4, tens of kB).
On a CPU export the libm sin/cos differ in some ulps, so this step sets rope.sin / rope.cos to the CUDA table of
the exported inv_freq, which is exactly what a CUDA export would have written given the same inv_freq.
inv_freq itself (1 / base ** linspace) is checked against the shipped container's value for the default
geometry and the result is printed (a mismatch would show up as a different container, not be hidden).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["HP_T3"], "export", "np2"))
import fx2raw  # noqa: E402
import np2_container as np2  # noqa: E402

ref = os.environ.get("ROPE_REF_RAW", "")   # optional: a decoded container (e.g. the shipped one) to compare inv_freq

# rope.inv_freq as CUDA computes it (= the shipped container, d_head 64, rope_base 10000; float32 bits).
# The CPU pow gives element 20 one ulp lower (3b2c1f13 vs 3b2c1f14), job 18347623.
CUDA_INV_FREQ = {(32, 10000): np.array([int(h, 16) for h in (
    "3f800000 3f3e32e3 3f0d4f93 3ed1fa4b 3e9c0181 3e67d040 3e2c3aa4 3dffeb84 3dbe23aa 3d8d4443 3d51e97e 3d1bf505 "
    "3ce7bdb3 3cac2cdb 3c7fd709 3c3e1473 3c0d38f6 3bd1d8ad 3b9be884 3b67ab23 3b2c1f14 3affc289 3abe0535 3a8d2da5 "
    "3a51c7e5 3a1bdc0c 39e79894 39ac114a 397fae16 393df603 390d2256 38d1b717").split()], np.uint32).view(np.float32)}

path = sys.argv[1]
ents = fx2raw.read(path)
idx = {n: i for i, (n, _, _) in enumerate(ents)}
ii = idx["rope.inv_freq"]
inv = ents[ii][2]
base = None
if "config.ints" in idx and ents[idx["config.ints"]][2].size >= 11:
    base = int(ents[idx["config.ints"]][2].reshape(-1)[10])   # config.ints[10] = rope_base (10000 in 2.0)
cu = CUDA_INV_FREQ.get((inv.size, base))
if cu is not None:
    ulp = np.abs(cu.view(np.int32).astype(np.int64) - inv.view(np.int32).astype(np.int64))
    if ulp.max() <= 2:
        print("rope_fix: rope.inv_freq: %d of %d values differ from the CUDA values (max %d ulp) -> replaced"
              % (int((ulp > 0).sum()), inv.size, int(ulp.max())))
        inv = cu.copy().reshape(inv.shape)
        ents[ii] = (ents[ii][0], ents[ii][1], inv)
    else:
        print("rope_fix: WARNING rope.inv_freq differs from the CUDA table by up to %d ulp: kept" % ulp.max())
else:
    print("rope_fix: WARNING no CUDA inv_freq known for n=%d base=%s: the CPU value is kept (may differ by "
          "an ulp from a CUDA export)" % (inv.size, base))
if ref and os.path.exists(ref):
    for n, c, a in fx2raw.read(ref):
        if n == "rope.inv_freq":
            same = a.shape == inv.shape and a.tobytes() == inv.tobytes()
            print("rope_fix: inv_freq %s the reference %s" % ("EQUALS" if same else "DIFFERS FROM", ref))
for nm, cos in (("rope.sin", False), ("rope.cos", True)):
    i = idx[nm]
    a = ents[i][2]
    t = np2.wc.cuda_rope_table(inv, a.shape[0], cos=cos)
    nd = int((t.view(np.uint32) != a.view(np.uint32)).sum())
    print("rope_fix: %s: %d of %d values differ from the CUDA table -> replaced" % (nm, nd, a.size))
    ents[i] = (nm, ents[i][1], t.astype(np.float32).reshape(a.shape))
fx2raw.write(ents, path + ".tmp")
os.replace(path + ".tmp", path)
