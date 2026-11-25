#!/usr/bin/env python3
"""bake48.py <arm dir> <mode c1|ecsq|dq8> <lambda>: the codes an arm deploys, and their statistics.
Final model (train/model.tch): levels as the training forward chose them (dq8/ecsq: one pass with the last dumped rate
tables; c1: round-and-clamp = the strict quantizer) -> baked/model.tch (w = L * bf16(s), so the strict scalar quantizer
reproduces L exactly).  Every epoch milestone: the same rule, tables re-estimated (3 passes from the final tables).
Bytes = adaptive KT code length per (tensor, context): context = tensor (c1, ecsq) or (tensor, trellis state) (dq8);
slot 48 calibrated this model on p2l2x20's codes to +0.2 % of the real NP2 coder.  Writes baked/stats.json."""
import glob
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dq_fq as D  # noqa: E402

A, MODE, LAM = sys.argv[1], sys.argv[2], float(sys.argv[3])
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def kt_bits(counts):
    c = counts.double()
    K, n = c.numel(), c.sum()
    lg = torch.special.gammaln if hasattr(torch, "special") else torch.lgamma
    return float((torch.lgamma(n + K / 2) - math.lgamma(K / 2) - (torch.lgamma(c + 0.5) - math.lgamma(0.5)).sum()) / math.log(2))


def codes(sd, tables, passes):
    names = [k[: -len(".quantize_weight.scale")] for k in sd if k.endswith(".quantize_weight.scale")
             and (k[: -len(".quantize_weight.scale")] + ".quantize_weight.qrow") in sd]
    X, S, Q = {}, {}, {}
    for n in names:
        s = sd[n + ".quantize_weight.scale"].reshape(-1).to(torch.bfloat16).float().clamp_min(1e-30)
        X[n] = (sd[n + ".weight"].float() / s.view(-1, 1)).to(dev)
        S[n] = s
        Q[n] = sd[n + ".quantize_weight.qrow"].float().reshape(-1).to(dev)
    out = {}
    for it in range(passes):
        groups = {}
        for n in names:
            groups.setdefault(X[n].shape[1], []).append(n)
        if MODE == "dq8":
            cnt = torch.zeros(8, 9, device=dev)
        else:
            cnt = torch.zeros(1, 15, device=dev)
        bits = tables.bits().to(dev) if tables is not None else None
        for C, ns in groups.items():
            Xg = torch.cat([X[n] for n in ns], 0)
            qg = torch.cat([Q[n] for n in ns], 0)
            if MODE == "c1":
                L = torch.maximum(torch.minimum(Xg.round(), qg.view(-1, 1)), -qg.view(-1, 1))
                ST = torch.zeros_like(L, dtype=torch.long)
                sym = (L + 7).long()
            elif MODE == "ecsq":
                L = D.scalar_rdo(Xg, bits, LAM, qg)
                ST = torch.zeros_like(L, dtype=torch.long)
                sym = (L + 7).long()
                cnt[0] += torch.bincount(sym.flatten(), minlength=15).float()
            else:
                L, K, ST = D.viterbi_dq8(Xg.clamp(-7.5, 7.5), bits, LAM)
                sym = K + torch.where(torch.tensor(D.QID8, device=dev)[ST] == 0, 3, 4)
                cnt.index_put_((ST.flatten(), sym.flatten()), torch.ones(sym.numel(), device=dev), accumulate=True)
            r0 = 0
            for n in ns:
                r = X[n].shape[0]
                out[n] = (L[r0:r0 + r], ST[r0:r0 + r], sym[r0:r0 + r])
                r0 += r
        if tables is not None and it < passes - 1:
            tables.update(cnt, ema=0.0)
    return out, S


def stats(out):
    tot_bits = n = odd = zero = pm7 = 0
    for nm, (L, ST, sym) in out.items():
        if MODE == "dq8":
            for s in range(8):
                m = ST == s
                if m.any():
                    tot_bits += kt_bits(torch.bincount(sym[m], minlength=9)[: 7 if D.QID8[s] == 0 else 9].cpu())
        else:
            tot_bits += kt_bits(torch.bincount(sym.flatten(), minlength=15).cpu())
        n += L.numel()
        odd += int((L.abs() % 2 == 1).sum())
        zero += int((L == 0).sum())
        pm7 += int((L.abs() == 7).sum())
    return {"n": n, "bytes": tot_bits / 8, "bpw": tot_bits / n, "odd": odd / n, "zero": zero / n, "pm7": pm7 / n}


def load_tables():
    if MODE == "c1":
        return None
    t = D.Tables(MODE, dev)
    f = os.path.join(A, "train", "dq_tables.pt")
    if os.path.exists(f):
        t.p = torch.load(f, map_location="cpu", weights_only=False)["tables"]["p"].to(dev)
    return t


res = {"mode": MODE, "lam": LAM, "epochs": {}}
for m in sorted(glob.glob(os.path.join(A, "train", "milestones", "e*", "model.tch"))):
    ep = int(os.path.basename(os.path.dirname(m))[1:])
    o, _ = codes(torch.load(m, map_location="cpu", weights_only=True), load_tables(), 3 if MODE != "c1" else 1)
    res["epochs"][ep] = stats(o)
    print("epoch", ep, json.dumps(res["epochs"][ep]), flush=True)
sd = torch.load(os.path.join(A, "train", "model.tch"), map_location="cpu", weights_only=True)
o, S = codes(sd, load_tables(), 1)
res["final"] = stats(o)
print("final", json.dumps(res["final"]), flush=True)
os.makedirs(os.path.join(A, "baked"), exist_ok=True)
new = dict(sd)
for nm, (L, ST, sym) in o.items():
    new[nm + ".weight"] = (L.cpu() * S[nm].view(-1, 1)).to(sd[nm + ".weight"].dtype)
torch.save(new, os.path.join(A, "baked", "model.tch"))
json.dump(res, open(os.path.join(A, "baked", "stats.json"), "w"), indent=1)
