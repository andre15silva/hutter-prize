#!/usr/bin/env python3
"""cost31.py: exact per-weight cost (bits) that the NP2 container coder spends on every int4 weight.

  python -I cost31.py <upstream_root> <container> <out.npz>

Re-encodes the decoded container with upstream's writer (slot 03's instrumented np2lib.encode_np2 path, which is
byte-identical to the file), and wraps BinEncoder.encode_ctree so that every int4 symbol records
-log2 P(symbol) under the adaptive count tree *before* the update (the probability the range coder uses).
Only the final stream-A pass (after the bits-back permutation) is kept, so the arrays are in container order,
the order `np2_container.py read` / weights_to_tch see.

Output npz: for every int4 tensor  q/<name> (int8, rows x cols), c/<name> (float32 bits per weight; NaN on all-zero
rows), b/<name> (width bucket, int8; -1 on zero rows), zr/<name> (bits of the zero-row flag per row).
"""
import math
import os
import sys
import time

sys.path.insert(0, os.environ.get("NP2LIB_DIR", "/proj/assert-berzelius/users/x_andaf/hutter-prize/harness/analysis"))
import numpy as np  # noqa: E402

import np2lib  # noqa: E402

up, path, out = sys.argv[1:4]
npc, wc = np2lib.load_upstream(up)
orig = open(path, "rb").read()
es = npc.read_container(path)
print("read %s: %d tensors, tensors sha %s" % (path, len(es), npc.tensors_sha(es)), flush=True)

REC = {"on": False, "sym": [], "zr": [], "models": None}
_orig_ctree = wc.BinEncoder.encode_ctree


def ctree_cost(tree, nbits, symbol):
    node, c = 1, 0.0
    for k in range(nbits - 1, -1, -1):
        bit = (symbol >> k) & 1
        p0 = wc._count_prob(tree, node) / 2048.0
        c -= math.log2(p0 if bit == 0 else 1.0 - p0)
        node = (node << 1) | bit
    return c


def ctree_rec(self, tree, nbits, symbol, limit):
    if REC["on"]:
        c = ctree_cost(tree, nbits, symbol)
        if nbits == 4:
            REC["sym"].append(c)
        else:
            REC["zr"].append(c)
    return _orig_ctree(self, tree, nbits, symbol, limit)


wc.BinEncoder.encode_ctree = ctree_rec
_orig_cv = npc.code_values
RES = {}


def cv_rec(enc, models, e, encoding, cn):
    if encoding != wc.ENC_INT4W:
        return _orig_cv(enc, models, e, encoding, cn)
    REC["on"], REC["sym"], REC["zr"] = True, [], []
    _orig_cv(enc, models, e, encoding, cn)
    REC["on"] = False
    q2 = e.a.astype(np.int32).reshape(e.rows(), -1)
    coded, b = np2lib.width_buckets(q2)
    c = np.full(q2.shape, np.nan, dtype=np.float32)
    c[coded] = np.asarray(REC["sym"], dtype=np.float32).reshape(-1, q2.shape[1])
    bb = np.full(q2.shape, -1, dtype=np.int8)
    bb[coded] = b
    RES[e.name] = (q2.astype(np.int8), c, bb, np.asarray(REC["zr"], dtype=np.float32))   # last pass wins


npc.code_values = cv_rec
t = time.time()
blob, K, perm, led = np2lib.encode_np2(npc, es, k=True, fw=True, ledger=True)
print("instrumented re-encode: %d B, %s (%.0f s)" % (len(blob), "BYTE-IDENTICAL" if blob == orig else "DIFFERENT", time.time() - t))
assert blob == orig
# the arrays recorded in the final A pass belong to the permuted tensors = the file order; check against the file
fe = {x.name: x.a for x in es}
pe = {x.name: x.a for x in perm}
d = {}
tot = 0.0
nw = 0
for name, (q, c, bb, zr) in RES.items():
    assert np.array_equal(q.reshape(-1), pe[name].astype(np.int8).reshape(-1)), name
    assert np.array_equal(pe[name], fe[name]), "permuted != file order for " + name
    d["q/" + name], d["c/" + name], d["b/" + name], d["zr/" + name] = q, c, bb, zr
    tot += np.nansum(c) + zr.sum()
    nw += q.size
print("int4 tensors %d, weights %d, coded bits %.0f = %.0f B (%.4f bits/weight)" % (len(RES), nw, tot, tot / 8, tot / nw))
led_int4 = sum(r["value_bytes"] for r, e in zip(led["rows"], perm) if r["enc"] == wc.ENC_INT4W)
print("ledger value bytes of the int4 tensors: %.0f B" % led_int4)
np.savez_compressed(out, **d)
print("wrote", out)
