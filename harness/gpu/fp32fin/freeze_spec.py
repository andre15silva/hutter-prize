#!/usr/bin/env python3
"""freeze_spec.py <out.npz> <out_maj.tch> <min_flips> <milestone model.tch e15> ... <e20> (slot 40, arm b; post hoc).

Oscillating codes = int4 codes (clamp(round(w / bf16(s)), +-qrow)) that change at least <min_flips> times between
consecutive milestones. Each is fixed to its MAJORITY value over the milestones (ties: the most recent of the tied
values). Rows whose weight scale changes sign, or has |s| < 2^-19, in any milestone are excluded (near-dead rows).
Writes <out.npz> {quantizer base name: int64 [k, 2] = (flat index, code)} and <out_maj.tch> = the last state with
every frozen latent set to code * bf16(s) (cell centre), i.e. the no-training version ("majority vote") of the arm.
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__file__))
from flips import codes  # noqa: E402

out, out_maj, kmin, files = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
sds = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
cs = [codes(sd) for sd in sds]
last = {k: v.clone() for k, v in sds[-1].items()}
spec, n_tot, n_fr, by_k, hist = {}, 0, 0, {}, {}
for n in cs[-1]:
    Q = torch.stack([c[n][0] for c in cs])            # [M, rows, cols]
    S = torch.stack([c[n][2] for c in cs])            # [M, rows] (bf16-rounded scales)
    nfl = (Q[1:] != Q[:-1]).sum(0)
    bad_row = ((S.sign() != S[-1].sign()).any(0)) | (S.abs() < 2 ** -19).any(0)
    m = (nfl >= kmin) & ~bad_row[:, None]
    n_tot += Q[0].numel(); n_fr += int(m.sum())
    for v, c in zip(*torch.unique(nfl, return_counts=True)):
        hist[int(v)] = hist.get(int(v), 0) + int(c)
    if not m.any():
        continue
    idx = m.flatten().nonzero().flatten()
    Qf = Q.reshape(Q.shape[0], -1)[:, idx]            # [M, k]
    best = Qf[-1].clone(); bestc = torch.zeros(best.shape, dtype=torch.long)
    for t in range(Qf.shape[0]):                      # majority; later milestones win ties (>=)
        cnt = (Qf == Qf[t]).sum(0)
        upd = cnt >= bestc
        best[upd] = Qf[t][upd]; bestc[upd] = cnt[upd]
    spec[n] = np.stack([idx.numpy(), best.long().numpy()], 1)
    w = last[n + ".weight"]; s = cs[-1][n][2]
    rows = idx // w.shape[1]
    wf = w.view(-1).clone()
    wf[idx] = (best * s[rows]).to(w.dtype)
    last[n + ".weight"] = wf.view_as(w)
    by_k[n] = int(m.sum())
np.savez(out, **spec)
torch.save(last, out_maj)
chg = sum(int((torch.from_numpy(spec[n][:, 1]) != cs[-1][n][0].flatten()[torch.from_numpy(spec[n][:, 0])]).sum()) for n in spec)
print(json.dumps({"codes": n_tot, "flip_count_hist": hist, "min_flips": kmin, "frozen": n_fr, "frozen_share": n_fr / n_tot,
                  "frozen_codes_differing_from_last": chg, "tensors": len(spec)}, indent=1))
