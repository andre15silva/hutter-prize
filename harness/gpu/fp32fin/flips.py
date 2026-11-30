#!/usr/bin/env python3
"""flips.py <a/model.tch> <b/model.tch> [out.json]: int4 code flips between two quantised states (slot 40).

Codes as rx3a.install_mixed return_ints: q = clamp(round(w_fp32 / bf16(scale)), -qrow, qrow), one scale per row.
Reports: share of codes that change, by |Δq|, by layer kind, codes that changed sign or moved to/from 0, the share of
weights whose latent value lies within d of a rounding boundary (|frac(w/s) - 0.5| < d), row scales that changed,
and the movement of the latent weights in step units. Non-quantised parameters: max/mean relative change.
"""
import json
import sys
from collections import defaultdict

import torch


def codes(sd):
    out = {}
    for k, v in sd.items():
        if not k.endswith(".quantize_weight.qrow"):
            continue
        base = k[: -len(".quantize_weight.qrow")]
        w = sd[base + ".weight"].float()
        s = sd[base + ".quantize_weight.scale"].to(torch.bfloat16).float()
        q = v.float()
        x = w.view(w.shape[0], -1) / s.view(-1, 1)
        out[base] = (torch.maximum(torch.minimum(x.round(), q.view(-1, 1)), -q.view(-1, 1)), x, s, q)
    return out


def kind(name):
    for t in ("mlp.up", "mlp.down", "attention.query", "attention.key", "attention.value", "attention.output_projection",
              "gate_projection", "embedding", "unembedding", "value_embeddings", "prior_embedding"):
        if t in name:
            return t
    return "other"


def main():
    a = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    b = torch.load(sys.argv[2], map_location="cpu", weights_only=True)
    ca, cb = codes(a), codes(b)
    tot = 0; live = 0; ch = 0; by_d = defaultdict(int); by_k = defaultdict(lambda: [0, 0]); sign = 0; zero_in = 0; zero_out = 0
    near = {0.01: 0, 0.02: 0, 0.05: 0, 0.1: 0}
    scale_changed = 0; nrows = 0; mov = []
    for n in ca:
        qa, xa, sa, qra = ca[n]; qb, xb, sb, qrb = cb[n]
        assert qa.shape == qb.shape
        m = (qra.view(-1, 1) > 0).expand_as(qa) & (sa.view(-1, 1) != 0).expand_as(qa)
        d = (qa - qb)[m]
        tot += qa.numel(); live += int(m.sum()); c = int((d != 0).sum()); ch += c
        for v, cnt in zip(*torch.unique(d.abs(), return_counts=True)):
            by_d[int(v)] += int(cnt)
        k = kind(n); by_k[k][0] += int(m.sum()); by_k[k][1] += c
        sign += int(((qa * qb) < 0)[m].sum())
        zero_in += int(((qa != 0) & (qb == 0))[m].sum()); zero_out += int(((qa == 0) & (qb != 0))[m].sum())
        fr = (xb - xb.floor() - 0.5).abs()[m & (xb.abs() < qrb.view(-1, 1))]
        for t in near:
            near[t] += int((fr > 0.5 - t).sum())  # within t (in step units) of a rounding boundary
        scale_changed += int((sa.to(torch.bfloat16) != sb.to(torch.bfloat16)).sum()); nrows += sa.numel()
        mov.append((xb - xa)[m].abs())
    mv = torch.cat(mov)
    other = {}
    for k in a:
        if k.endswith((".scale", ".qrow")) or k.replace(".weight", "") in ca:
            continue
        if a[k].dtype.is_floating_point:
            da = (b[k].float() - a[k].float()).abs()
            other[k] = (float(da.max()), float(da.mean() / (a[k].float().abs().mean() + 1e-30)))
    oth_max = sorted(other.items(), key=lambda kv: -kv[1][1])[:5]
    act = [k for k in a if k.endswith("quantize_activation.scale")]
    act_rel = [float(((b[k] - a[k]).abs() / a[k].abs().clamp_min(1e-30)).max()) for k in act]
    r = {
        "a": sys.argv[1], "b": sys.argv[2], "codes_total": tot, "codes_live": live, "changed": ch,
        "changed_share": ch / live, "by_abs_delta": dict(sorted(by_d.items())),
        "by_kind": {k: {"live": v[0], "changed": v[1], "share": v[1] / max(v[0], 1)} for k, v in sorted(by_k.items())},
        "sign_flips": sign, "to_zero": zero_in, "from_zero": zero_out,
        "near_boundary_share_in_b": {str(t): near[t] / live for t in near},
        "rows": nrows, "row_scales_changed_bf16": scale_changed,
        "latent_move_steps": {"mean": float(mv.mean()), "median": float(mv.median()),
                              "p99": float(mv.kthvalue(max(1, int(0.99 * mv.numel()))).values)},
        "act_scale_max_rel_change": max(act_rel) if act_rel else None,
        "nonquant_top_rel_change": oth_max,
    }
    s = json.dumps(r, indent=1)
    print(s)
    if len(sys.argv) > 3:
        open(sys.argv[3], "w").write(s)


if __name__ == "__main__":
    main()
