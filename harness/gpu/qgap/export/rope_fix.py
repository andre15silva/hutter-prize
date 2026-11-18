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

path = sys.argv[1]
ents = fx2raw.read(path)
idx = {n: i for i, (n, _, _) in enumerate(ents)}
inv = ents[idx["rope.inv_freq"]][2]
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
