#!/usr/bin/env python
"""Code-occupancy histogram of a milestone / model.tch (train venv: torch + numpy).

Usage: occupancy.py <milestone_dir | model.tch> [--out file.tsv] [--epoch N]

How codes are derived (read from harness/gpu/qgap/qeval.py, init_weight_scales/qrow_of):
  every per-row weight quantiser `<m>.quantize_weight` has a learned per-row `scale`
  (key `<m>.quantize_weight.scale`) and an optional per-row integer range `qrow`
  (key `<m>.quantize_weight.qrow`, default qmax = 7). The latent float weight is `<m>.weight`
  and code = clamp(round(w / scale), -qrow, +qrow). The same formula is used in qeval's MSE scale
  search. Rows with scale 0 (all-zero rows) have code 0. Activation (batched) quantisers have no
  `.weight` partner and are skipped. Not verified bit-exactly against the trainer's forward
  (rounding mode / bf16 scale cast); the shares are a monitoring signal, not an export check.
Output TSV columns: tensor rows cols qmax_max share_0 share_pm1 ... share_pmQ dead_rows_share
(share_pmK = share of codes with |code| == K; the shares of the K = 0..qmax_max columns sum to 1).
"""
import os
import sys

import torch


def main():
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        del args[i:i + 2]
    if "--epoch" in args:  # accepted for the sidecar's convenience, unused
        i = args.index("--epoch")
        del args[i:i + 2]
    p = args[0]
    if os.path.isdir(p):
        p = os.path.join(p, "model.tch")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    names = sorted(k[:-len(".quantize_weight.scale")] for k in sd if k.endswith(".quantize_weight.scale"))
    rows_out = []
    qtop = 0
    for n in names:
        wk = n + ".weight"
        if wk not in sd or sd[wk].dim() != 2:
            continue
        w = sd[wk].float()
        s = sd[n + ".quantize_weight.scale"].float().reshape(-1)
        if s.numel() != w.shape[0]:
            continue
        qk = n + ".quantize_weight.qrow"
        q = sd[qk].float().reshape(-1) if qk in sd else torch.full((w.shape[0],), 7.0)
        sc = torch.where(s == 0, torch.ones_like(s), s)[:, None]
        c = torch.maximum(torch.minimum((w / sc).round(), q[:, None]), -q[:, None])
        c = torch.where((s == 0)[:, None], torch.zeros_like(c), c).abs().long()
        qm = int(q.max().item())
        qtop = max(qtop, qm)
        h = torch.bincount(c.reshape(-1), minlength=qm + 1).double() / c.numel()
        dead = float((c.amax(1) == 0).double().mean())
        rows_out.append((n, w.shape[0], w.shape[1], qm, h.tolist(), dead))
    if not rows_out:
        sys.stderr.write("no quantised tensors found in %s (keys: %s ...)\n" % (p, list(sd)[:5]))
        sys.exit(2)
    lines = ["\t".join(["tensor", "rows", "cols", "qmax_max"] + ["share_0"] + ["share_pm%d" % k for k in range(1, qtop + 1)] + ["dead_rows_share"])]
    for n, r, cl, qm, h, dead in rows_out:
        h = h + [0.0] * (qtop + 1 - len(h))
        lines.append("\t".join([n, str(r), str(cl), str(qm)] + ["%.6f" % x for x in h] + ["%.6f" % dead]))
    txt = "\n".join(lines) + "\n"
    if out:
        with open(out, "w") as f:
            f.write(txt)
    else:
        sys.stdout.write(txt)


if __name__ == "__main__":
    main()
