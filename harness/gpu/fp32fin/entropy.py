#!/usr/bin/env python3
"""entropy.py <model.tch> [...]: order-0 code entropy of a quantised state, exactly as qeval.code_stats (slot 04)
but from the state dict (no GPU): codes clamp(round(w / bf16(scale)), -qrow, qrow); live rows = max|q| > 0;
pools = c1_rate_v2 id7 classes (max|q| <= 1, 3, 7, 15, > 15). Prints code_MB_pooled per file."""
import json
import sys

import torch


def stats(sd):
    centers = 63
    hist_all = torch.zeros(centers, dtype=torch.float64)
    hist_pool = torch.zeros((6, centers), dtype=torch.float64)
    for k, qv in sd.items():
        if not k.endswith(".quantize_weight.qrow"):
            continue
        b = k[: -len(".quantize_weight.qrow")]
        w = sd[b + ".weight"].float(); w = w.view(w.shape[0], -1)
        s = sd[b + ".quantize_weight.scale"].reshape(-1).to(torch.bfloat16).float()
        q = qv.float()
        safe = torch.where(s == 0, torch.ones_like(s), s)
        x = w / safe[:, None]
        ints = torch.maximum(torch.minimum(x.round(), q[:, None]), -q[:, None])
        ints = torch.where((s == 0)[:, None], torch.zeros_like(ints), ints)
        mx = ints.abs().amax(1); live = mx > 0
        il = ints[live].long() + 31
        pool = 1 + (mx[live] > 1).long() + (mx[live] > 3).long() + (mx[live] > 7).long() + (mx[live] > 15).long()
        hist_all += torch.bincount(il.flatten(), minlength=centers).double()
        for p in range(1, 6):
            sel = pool == p
            if sel.any():
                hist_pool[p] += torch.bincount(il[sel].flatten(), minlength=centers).double()

    def H(h):
        t = h.sum()
        if t == 0:
            return 0.0, 0
        p = h[h > 0] / t
        return float(-(p * p.log2()).sum()), int(t)

    bits = 0.0
    for p in range(1, 6):
        hp, n_p = H(hist_pool[p]); bits += hp * n_p
    h_all, n_all = H(hist_all)
    return {"n_codes": n_all, "H_all_bits": h_all, "code_MB_pooled": bits / 8e6, "bits_per_weight_pooled": bits / n_all,
            "frac_zero": float(hist_all[31] / n_all)}


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(json.dumps({"file": f, **stats(torch.load(f, map_location="cpu", weights_only=True))}))
