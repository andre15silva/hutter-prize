#!/usr/bin/env python3
"""compare107.py CHECKDIR: engine (row_ce, HP107_MINSCALE 0..3) vs PyTorch (eval107.py) on the same documents.

Prints per variant: engine bits/token and delta vs MS0 (ratio-estimator SE over documents), the PyTorch delta of the
matching arm, the per-document correlation of the two deltas, and the engine-vs-PyTorch static offset.
Writes CHECKDIR/compare.json.  Standard library + numpy."""
import json
import os
import sys

import numpy as np

D = sys.argv[1]
# engine variant k : PyTorch arm index (default MS1..3 = arms 1..3)
PAIRS = [tuple(int(v) for v in x.split(":")) for x in (sys.argv[2] if len(sys.argv) > 2 else "1:1,2:2,3:3").split(",")]
T = json.load(open(os.path.join(D, "torch.json")))
docs = [int(x) for x in open(os.path.join(D, "docs.txt")).read().split()]
td = T["docs"]
assert [d["doc"] for d in td] == docs[:len(td)], "torch document order differs"
n = len(td)
arms = list(T["bits_per_token"].keys())
tsc = np.array([d["scored"] for d in td], dtype=np.float64)
tb = {a: np.array([d[a] for d in td]) for a in arms}


def eng(m):
    rows = [l.split("\t") for l in open(os.path.join(D, "ms%d.perdoc.tsv" % m))]
    return np.array([int(r[1]) for r in rows], dtype=np.float64), np.array([float(r[2]) for r in rows])


def se_ratio(dif, cnt):
    m = dif.sum() / cnt.sum()
    r = dif - m * cnt
    k = len(dif)
    return m, float(np.sqrt(k / max(k - 1, 1) * (r ** 2).sum()) / cnt.sum())


c0, e0 = eng(0)
c0, e0 = c0[:n], e0[:n]
assert np.array_equal(c0, tsc), "scored rows per document differ between engine and PyTorch"
out = {"docs": n, "scored": int(tsc.sum()), "engine_ms0": float(e0.sum() / c0.sum()),
       "torch_static": float(tb[arms[0]].sum() / tsc.sum())}
m, s = se_ratio(e0 - tb[arms[0]], tsc)
out["engine_minus_torch_static"] = dict(delta=m, se=s)
print("documents %d, scored %d; engine MS0 %.6f, torch static %.6f, engine - torch %+.6f (se %.6f)" % (
    n, tsc.sum(), out["engine_ms0"], out["torch_static"], m, s))
pairs = {k: arms[i] for k, i in PAIRS}
out["variants"] = {}
for k, arm in pairs.items():
    ck, ek = eng(k)
    ck, ek = ck[:n], ek[:n]
    de = ek - e0
    dt = tb[arm] - tb[arms[0]]
    me, se_e = se_ratio(de, tsc)
    mt, se_t = se_ratio(dt, tsc)
    md, se_d = se_ratio(de - dt, tsc)
    r = float(np.corrcoef(de / tsc, dt / tsc)[0, 1])
    out["variants"]["ms%d" % k] = dict(engine=dict(delta=me, se=se_e), torch_arm=arm, torch=dict(delta=mt, se=se_t),
                                       engine_minus_torch=dict(delta=md, se=se_d), per_doc_corr=r,
                                       engine_bits_per_token=float(ek.sum() / ck.sum()))
    print("MS%d: engine %+.6f (se %.6f) | torch %-75s %+.6f (se %.6f) | engine - torch %+.6f (se %.6f) | per-doc r %.3f" % (
        k, me, se_e, arm, mt, se_t, md, se_d, r))
out["torch_arms"] = {}
for arm in arms[1:]:
    mt, se_t = se_ratio(tb[arm] - tb[arms[0]], tsc)
    print("torch arm %-80s %+.6f (se %.6f)" % (arm, mt, se_t))
    out["torch_arms"][arm] = dict(delta=mt, se=se_t)
json.dump(out, open(os.path.join(D, "compare.json"), "w"), indent=1)
