#!/usr/bin/env python3
"""qwide.py <in.raw> <out.raw> [<tensor .q name> [<row>]]

Test input for "does the container writer accept |q| > 7": in a decoded container (FX2TFW01), one int4 weight
row gets codes 2q and bf16 scale s/2 (exact: exponent - 1), i.e. the same dequantised values on a +-14 grid.
Default: the first MLP up row (blocks.0.mlp.up.weight.q) whose max |q| is 7.  Prints what the v3/v5 encoding
picker of weights_compress_v3 chooses for that tensor before and after."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.environ["HP_T3"], "export", "np2"))
import fx2raw  # noqa: E402
import np2_container as np2  # noqa: E402

wc = np2.wc
src, dst = sys.argv[1], sys.argv[2]
tn = sys.argv[3] if len(sys.argv) > 3 else "blocks.0.mlp.up.weight.q"
ents = fx2raw.read(src)
idx = {n: i for i, (n, _, _) in enumerate(ents)}
qi, si = idx[tn], idx[tn[: -2] + ".scale"]
q = ents[qi][2].copy()
s = ents[si][2].copy()
q2 = q.reshape(q.shape[0], -1)
row = int(sys.argv[4]) if len(sys.argv) > 4 else int(np.flatnonzero(np.abs(q2).max(1) == 7)[0])
assert s[row] & 0x7F80 > 0x0080, "scale exponent too small to halve exactly"
enc0 = wc._pick_encoding_v5(tn, 0, q, wc._pick_encoding(tn, 0, q, {}), True)
q2[row] *= 2
s[row] -= 0x0080            # bf16: exponent - 1 = exact halving (normal numbers)
enc1 = wc._pick_encoding_v5(tn, 0, q, wc._pick_encoding(tn, 0, q, {}), True)
ents[qi] = (tn, 0, q)
ents[si] = (ents[si][0], 1, s)
fx2raw.write(ents, dst)
print("qwide: %s row %d: codes x2 (range %d..%d), scale %s -> %s; v5 encoding of the tensor %d -> %d "
      "(ENC_INT4W=%d, ENC_RAW=%d)" % (tn, row, int(q2[row].min()), int(q2[row].max()), hex(int(s[row]) + 0x80),
                                       hex(int(s[row])), enc0, enc1, wc.ENC_INT4W, wc.ENC_RAW))
