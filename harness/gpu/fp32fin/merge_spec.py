#!/usr/bin/env python3
"""merge_spec.py <out.npz> <a.npz> <b.npz>: union of two freeze specs (freeze_spec.py format); a wins on overlap."""
import sys

import numpy as np

out, a, b = sys.argv[1], np.load(sys.argv[2]), np.load(sys.argv[3])
res, n_a, n_new = {}, 0, 0
for k in sorted(set(a.files) | set(b.files)):
    A = a[k] if k in a.files else np.zeros((0, 2), np.int64)
    B = b[k] if k in b.files else np.zeros((0, 2), np.int64)
    Bn = B[~np.isin(B[:, 0], A[:, 0])]
    res[k] = np.concatenate([A, Bn]); n_a += len(A); n_new += len(Bn)
np.savez(out, **res)
print("merged:", n_a, "from", sys.argv[2], "+", n_new, "new from", sys.argv[3], "=", n_a + n_new)
