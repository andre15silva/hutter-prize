#!/usr/bin/env python3
"""diff_raw.py <a.raw> <b.raw>: tensor-by-tensor comparison of two FX2TFW01 files (e.g. two decoded containers):
names and order, dtype codes, shapes, values.  For a differing tensor: number of differing elements and rows,
max |diff| (as float for f32/bf16), and whether b is a row permutation of a.  Exit 0 iff identical."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fx2raw  # noqa: E402


def as_float(code, a):
    if code == 1:
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float64)


A, B = fx2raw.read(sys.argv[1]), fx2raw.read(sys.argv[2])
na, nb = [e[0] for e in A], [e[0] for e in B]
print("tensors: %d vs %d" % (len(A), len(B)))
if na != nb:
    print("NAMES/ORDER DIFFER: only in a %s, only in b %s, same set but other order %s" % (
        sorted(set(na) - set(nb))[:10], sorted(set(nb) - set(na))[:10], set(na) == set(nb)))
db = {e[0]: e for e in B}
nd = 0
for name, ca, a in A:
    if name not in db:
        continue
    _, cb, b = db[name]
    if ca != cb or a.shape != b.shape:
        print("DIFF %s: code %d/%d shape %s/%s" % (name, ca, cb, a.shape, b.shape))
        nd += 1
        continue
    if a.tobytes() == b.tobytes():
        continue
    nd += 1
    a2, b2 = a.reshape(a.shape[0], -1) if a.ndim else a.reshape(1, 1), b.reshape(b.shape[0], -1) if b.ndim else b.reshape(1, 1)
    rows = np.flatnonzero((a2 != b2).any(1))
    fa, fb = as_float(ca, a2), as_float(cb, b2)
    perm = sorted(map(bytes, a2)) == sorted(map(bytes, b2))
    print("DIFF %s code %d shape %s: %d elements in %d rows (first rows %s), max|d| %.3g%s" % (
        name, ca, a.shape, int((a2 != b2).sum()), len(rows), rows[:6].tolist(),
        float(np.nanmax(np.abs(fa - fb))), ", b = row permutation of a" if perm else ""))
print("%d differing tensors" % nd)
sys.exit(1 if nd or na != nb else 0)
