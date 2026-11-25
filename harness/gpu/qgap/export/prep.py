#!/usr/bin/env python3
"""prep.py <in.tch> <work dir> [<mixed qmax npz>]

Prepares a trainer state of the quantised phases ("qat" or "fp32"; float weights + per-row weight scales +
activation scales, optionally `<module>.qrow` buffers) for upstream's export_v3_ar.py:

  * per-row qmax ("mixed"): the npz given on the command line wins; else the `.qrow` buffers of the state are used
    (rx7r/rx3a save them when they ran with "mixed"); else no per-row ranges (every row clamped to +-7).
  * writes <work>/model.tch = the state without `.qrow` keys plus `.qrow` = the chosen ranges (export_v3_ar installs
    "mixed" before its strict load, so the buffers must be present exactly for the modules of the npz),
    <work>/qrow.npz (if any) and <work>/cfg.json = upstream chain/08_export.json with out/mixed set.
A qat-phase state has the key set of the fp32 phase (upstream's fp32 stage loads the qat model.tch strictly).
"""
import json
import os
import sys

import numpy as np
import torch

src, work = sys.argv[1], sys.argv[2]
npz = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else ""
T3 = os.environ["HP_T3"]
os.makedirs(work, exist_ok=True)

sd = torch.load(src, map_location="cpu", weights_only=True)
ck_q = {k[: -len(".qrow")]: v.float().numpy() for k, v in sd.items() if k.endswith(".qrow")}
sd = {k: v for k, v in sd.items() if not k.endswith(".qrow")}
n_scale = sum(1 for k in sd if k.endswith(".quantize_weight.scale"))
assert n_scale, "no *.quantize_weight.scale in %s: not a qat/fp32-phase state" % src

qrow, origin = None, "none"
if npz:
    z = np.load(npz)
    qrow = {k: z[k].astype(np.float32) for k in z.files}
    origin = "npz " + npz
    if ck_q:
        diff = sum(int((ck_q[k] != qrow[k]).sum()) for k in qrow if k in ck_q and ck_q[k].shape == qrow[k].shape)
        print("prep: checkpoint has .qrow for %d modules; %d rows differ from the npz (npz used)" % (len(ck_q), diff))
elif ck_q:
    qrow, origin = ck_q, "checkpoint .qrow buffers"

cfg = json.load(open(os.path.join(T3, "chain", "08_export.json")))
cfg["out"] = work
if qrow is not None:
    for k, v in qrow.items():
        sd[k + ".qrow"] = torch.from_numpy(v.copy())
    np.savez(os.path.join(work, "qrow.npz"), **qrow)
    cfg["mixed"] = os.path.join(work, "qrow.npz")
    vals, cnt = np.unique(np.concatenate([v.ravel() for v in qrow.values()]), return_counts=True)
    print("prep: per-row qmax from %s: %d modules, rows by qmax %s" % (
        origin, len(qrow), {float(a): int(b) for a, b in zip(vals, cnt)}))
else:
    cfg.pop("mixed", None)
    print("prep: no per-row qmax (no npz, no .qrow in the state): every row clamped to +-7")
torch.save(sd, os.path.join(work, "model.tch"))
json.dump(cfg, open(os.path.join(work, "cfg.json"), "w"), indent=1)
print("prep: %d tensors (%d quantised weights) -> %s" % (len(sd), n_scale, work))
