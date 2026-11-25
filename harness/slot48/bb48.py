#!/usr/bin/env python3
"""bb48.py: slot 48 step 3, bits-back (free-energy) coding of near-tie int4 codes of p2l2x20.

  prep  <grad.pt> <outdir> [sigma]   cost vectors, r, soft set, variant weight files, predictions, variants.json
  score <outdir> <results.jsonl>     measured vs predicted, S accounting (both slopes, overhead models)

Per weight (row o, col i) of the 155 int4 tensors, code q, step s_o, alternatives k in q + {-2..2} within +-qrow:
  dL_k  = g.(k-q)s / ln2 + kappa (k-q)^2           bits of data over the stream
          g = (g_all - g_slice) * n_all / (n_all - n_slice)   (selection gradient, held out from the measured slice)
          kappa = 0.5 * G_oo A_ii / N_rows * s^2 * n_all / n_kfac / ln2  (slot 31 K-FAC, 1.01 M tokens; layers without
          K-FAC factors - the 7 lookup tables - get kappa from |g|-free fallback: they are kept at q)
  R_k   = -log2 p_t(k)  per-tensor order-0 table of the p2l2x20 codes (+0.5)
  c_k   = 2 R_k + sigma dL_k   (bits of S; two copies of the weights, data at slope sigma)
  k*    = argmin c_k ;  r_k ∝ p_k 2^(-sigma dL_k / 2)   (minimises 2 KL(r||p) + sigma E_r[dL])
Variants: V1 k* everywhere; V2/V3 soft set (H(r) > HMIN) sampled from r (seeds 1, 2), others k*; V4 soft set sampled,
others q.  Predictions on the slice: g_slice.delta + 0.5 * (diag F or K-FAC Kronecker) * n_slice / n_kfac.
"""
import json
import math
import os
import sys

import numpy as np
import torch

RUNS = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs"
P2 = RUNS + "/04-qgap/full/arms/p2l2x20/train/model.tch"
KFAC = [RUNS + "/s31/r1/mid_%d.pt" % i for i in range(4)]
LN2 = math.log(2.0)
HMIN = 0.1
OFFS = np.arange(-2, 3)


def bf16(x):
    return x.to(torch.bfloat16).double()


def load_kfac():
    A, G = {}, {}
    n = 0
    for f in KFAC:
        m = torch.load(f, map_location="cpu", weights_only=False)
        n += m["n_scored"]
        for k, v in m["kfacA"].items():
            A[k] = A.get(k, 0) + v.double()
        for k, v in m["kfacG"].items():
            G[k] = G.get(k, 0) + v.double()
        del m
    nrows = float(np.median([float(torch.trace(A["blocks.%d.mlp.up.weight" % b])) / 192.0 for b in range(16)]))
    return A, G, n, nrows


def prep(gradf, outd, sigma):
    os.makedirs(outd, exist_ok=True)
    gd = torch.load(gradf, map_location="cpu", weights_only=False)
    sd = torch.load(P2, map_location="cpu", weights_only=True)
    A, G, n_kfac, nrows = load_kfac()
    n_all, n_k = gd["n_all"], gd["n_k"]
    names = sorted(gd["q"].keys())
    rng1, rng2 = np.random.default_rng(1), np.random.default_rng(2)
    VARS = ("V1", "V2", "V3", "V4", "V4f10", "V4f01")
    W = {v: {} for v in VARS}
    rng3 = np.random.default_rng(3)
    tot = {v: {"rate_bits_det": 0.0, "kl_bits_soft": 0.0, "rate_q_soft": 0.0, "n_changed": 0, "n_soft": 0,
               "pred_lin_nats": 0.0, "pred_diag_nats": 0.0, "pred_kron_nats": 0.0, "pred_sel_bits": 0.0}
           for v in W}
    agg = {"n": 0, "n_soft": 0, "H_soft_bits": 0.0, "kl_soft": 0.0, "Rq_soft": 0.0, "Rkstar_soft": 0.0,
           "det_cost_soft": 0.0, "free_energy_soft": 0.0, "gain_soft_S_bits": 0.0, "gain_all_S_bits": 0.0,
           "v1_det_gain_S_bits_pred": 0.0, "n_kstar_ne_q": 0, "tensors_no_kfac": []}
    per_tensor = []
    for nm in names:
        q = gd["q"][nm].numpy().astype(np.int64)
        deq = gd["deq"][nm].double()
        scale = bf16(sd[nm + ".quantize_weight.scale"].reshape(-1))
        qrow = sd[nm + ".quantize_weight.qrow"].numpy().reshape(-1)
        s = scale.numpy()
        # check: deq == q * s (rows with all-zero codes excepted)
        chk = np.abs(deq.numpy() - q * s[:, None]).max()
        assert chk < 1e-6 * max(1.0, float(np.abs(deq.numpy()).max())), (nm, chk)
        R_, C_ = q.shape
        ga = gd["g_all"][nm].double().numpy()
        gk = gd["g_k"][nm].double().numpy()
        gsel = (ga - gk) * n_all / (n_all - n_k)
        key = nm + ".weight"
        has_k = key in A and A[key].shape[0] == C_ and key in G and G[key].shape[0] == R_
        if has_k:
            F = np.outer(torch.diagonal(G[key]).numpy(), torch.diagonal(A[key]).numpy()) / nrows   # nats/unit^2 (kfac)
        else:
            agg["tensors_no_kfac"].append(nm)
            F = None
        # rate table of this tensor
        cnt = np.bincount(q.ravel() + 7, minlength=15).astype(np.float64) + 0.5
        Rt = -np.log2(cnt / cnt.sum())
        K = q[..., None] + OFFS[None, None, :]                               # R x C x 5
        ok = (np.abs(K) <= qrow[:, None, None]) & (s[:, None, None] != 0)
        ok[..., 2] = True
        Kc = np.clip(K, -7, 7)
        Rk = Rt[Kc + 7]
        d = OFFS[None, None, :] * s[:, None, None]                           # weight change
        if F is not None:
            kap_full = 0.5 * F[..., None] * n_all / n_kfac                  # nats per unit^2 over the stream
            dL = (gsel[..., None] * d + kap_full * d * d) / LN2             # bits, stream
        else:
            dL = np.where(OFFS[None, None, :] == 0, 0.0, np.inf) * np.ones_like(d)
        dL = np.where(ok, dL, np.inf)
        c = 2 * Rk + sigma * dL
        kstar = np.take_along_axis(Kc, c.argmin(-1)[..., None], -1)[..., 0]
        # r ∝ p 2^(-sigma dL / 2)  ==  2^(-c/2)
        lr = np.where(np.isfinite(c), -0.5 * c * LN2, -np.inf)
        m = lr.max(-1, keepdims=True)
        Z = np.exp(lr - m).sum(-1, keepdims=True)
        r = np.exp(lr - m) / Z
        logp = -Rk * LN2
        with np.errstate(divide="ignore", invalid="ignore"):
            H = -np.where(r > 0, r * np.log2(r), 0.0).sum(-1)
            KL = np.where(r > 0, r * (np.log2(r) - logp / LN2), 0.0).sum(-1)
        free = -2.0 * (m[..., 0] + np.log(Z[..., 0])) / LN2                  # -2 log2 sum 2^(-c/2)
        detc = c.min(-1)
        c_q = c[..., 2]
        soft = (H > HMIN) & (F is not None)
        agg["n"] += q.size
        agg["n_soft"] += int(soft.sum())
        agg["H_soft_bits"] += float(H[soft].sum())
        agg["kl_soft"] += float(KL[soft].sum())
        agg["Rq_soft"] += float(Rk[..., 2][soft].sum())
        agg["Rkstar_soft"] += float(np.take_along_axis(Rk, c.argmin(-1)[..., None], -1)[..., 0][soft].sum())
        agg["det_cost_soft"] += float(detc[soft].sum())
        agg["free_energy_soft"] += float(free[soft].sum())
        agg["gain_soft_S_bits"] += float((detc - free)[soft].sum())
        agg["gain_all_S_bits"] += float((detc - free).sum())
        agg["v1_det_gain_S_bits_pred"] += float((c_q - detc).sum())
        agg["n_kstar_ne_q"] += int((kstar != q).sum())
        # cost of telling the decoder which weights are soft: indicator coded with a per-(tensor, q) static rate
        mb = 0.0
        for qv in np.unique(q):
            sel = q == qv
            nq, fq = int(sel.sum()), float(soft[sel].mean())
            if 0 < fq < 1:
                mb += nq * -(fq * math.log2(fq) + (1 - fq) * math.log2(1 - fq))
        agg["mask_bits_cond_q"] = agg.get("mask_bits_cond_q", 0.0) + mb
        # samples
        u1 = rng1.random(q.shape)[..., None]
        u2 = rng2.random(q.shape)[..., None]
        cr = np.cumsum(r, -1)
        k1 = np.take_along_axis(Kc, (u1 > cr).sum(-1, keepdims=True).clip(0, 4), -1)[..., 0]
        k2 = np.take_along_axis(Kc, (u2 > cr).sum(-1, keepdims=True).clip(0, 4), -1)[..., 0]
        u3 = rng3.random(q.shape)
        Ls = {"V1": kstar, "V2": np.where(soft, k1, kstar), "V3": np.where(soft, k2, kstar),
              "V4": np.where(soft, k1, q),
              "V4f10": np.where(soft & (u3 < 0.10), k1, q), "V4f01": np.where(soft & (u3 < 0.01), k1, q)}
        for v, L in Ls.items():
            W[v][key] = (L * s[:, None]).astype(np.float32)
            dq = (L - q).astype(np.float64)
            delta = dq * s[:, None]
            t = tot[v]
            t["n_changed"] += int((dq != 0).sum())
            sv = soft if v in ("V2", "V3", "V4") else (soft & (u3 < 0.10) if v == "V4f10" else
                                                      (soft & (u3 < 0.01) if v == "V4f01" else np.zeros_like(soft)))
            t["n_soft"] += int(sv.sum())
            det = ~sv
            t["rate_bits_det"] += float((Rt[L + 7] - Rt[q + 7])[det].sum())
            t["kl_bits_soft"] += float(KL[sv].sum())
            t["rate_q_soft"] += float(Rk[..., 2][sv].sum())
            t["pred_lin_nats"] += float((gk * delta).sum())
            # selection-gradient prediction for the whole stream (bits): what the RDO believed
            if F is not None:
                t["pred_sel_bits"] += float(((gsel * delta) + 0.5 * F * n_all / n_kfac * delta ** 2).sum() / LN2)
                t["pred_diag_nats"] += float((0.5 * F * delta ** 2).sum()) * n_k / n_kfac
                Dt = torch.from_numpy(delta)
                t["pred_kron_nats"] += float(0.5 * torch.trace(Dt.T @ G[key] @ Dt @ A[key]) / nrows) * n_k / n_kfac
        per_tensor.append({"name": nm, "n": int(q.size), "kfac": F is not None, "n_soft": int(soft.sum()),
                           "gain_soft_S_bits": float((detc - free)[soft].sum()),
                           "n_kstar_ne_q": int((kstar != q).sum())})
        print(nm, per_tensor[-1], flush=True)
    for v in W:
        np.savez(os.path.join(outd, v + ".npz"), **W[v])
    out = {"sigma": sigma, "n_all": n_all, "n_k": n_k, "k": gd["k"], "n_kfac": n_kfac, "nrows_kfac": nrows,
           "agg": agg, "variants": tot, "per_tensor": per_tensor,
           "base_bits_per_tok_all": gd["loss_all"] / n_all / LN2, "base_bits_per_tok_slice": gd["loss_k"] / n_k / LN2}
    for v, t in tot.items():
        t["pred_slice_bits_per_tok_diag"] = (t["pred_lin_nats"] + t["pred_diag_nats"]) / n_k / LN2
        t["pred_slice_bits_per_tok_kron"] = (t["pred_lin_nats"] + t["pred_kron_nats"]) / n_k / LN2
    json.dump(out, open(os.path.join(outd, "prep.json"), "w"), indent=1)
    var = [{"name": "V0", "state": "base", "ops": []}] + \
          [{"name": v, "state": "base", "ops": [], "weights": os.path.join(outd, v + ".npz")}
           for v in ("V4f01", "V4f10", "V4", "V1")]
    json.dump(var, open(os.path.join(outd, "variants.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_tensor",)}, indent=1))


def score(outd, resf):
    P = json.load(open(os.path.join(outd, "prep.json")))
    res = {}
    for ln in open(resf):
        d = json.loads(ln)
        res[d["name"]] = d
    b0 = res["V0"]["bits_per_tok"]
    n_all, n_k = P["n_all"], P["n_k"]
    rep = {"V0_slice_bits_per_tok": b0, "n_scored_slice": res["V0"]["n_scored"]}
    for v, t in P["variants"].items():
        if v not in res:
            continue
        meas = res[v]["bits_per_tok"] - b0
        pd, pk = t["pred_slice_bits_per_tok_diag"], t["pred_slice_bits_per_tok_kron"]
        dL_full_bits = meas * n_all            # measured slice rate applied to the stream (held-out selection)
        e = {"measured_dbits_per_tok": meas, "pred_diag": pd, "pred_kron": pk,
             "ratio_meas_over_pred_diag": meas / pd if pd else None,
             "ratio_meas_over_pred_kron": meas / pk if pk else None, "n_changed": t["n_changed"],
             "n_soft": t["n_soft"]}
        # rate per copy, bytes: deterministic part + soft part (KL + overhead) - what the soft weights cost before
        det_B = t["rate_bits_det"] / 8
        kl = t["kl_bits_soft"]
        nblk20 = kl / 20.0 if kl > 0 else 0
        ovh = {"none": 0.0, "lit5pct": 0.05 * kl, "oneshot20": nblk20 * (math.log2(21) + 1)}
        for on, ob in ovh.items():
            soft_B = (kl + ob - t["rate_q_soft"]) / 8
            for slope in (0.765, 0.5):
                e["dS_KB_%s_s%.3g" % (on, slope)] = (2 * (det_B + soft_B) + slope * dL_full_bits / 8) / 1e3
        res_v = e
        rep[v] = res_v
    # mask cost for a decoder-known soft set: static binary entropy over all weights, per copy
    a = P["agg"]
    f = a["n_soft"] / a["n"]
    hb = -(f * math.log2(f) + (1 - f) * math.log2(1 - f)) if 0 < f < 1 else 0.0
    rep["soft_fraction"] = f
    rep["mask_cost_KB_S"] = 2 * hb * a["n"] / 8 / 1e3
    rep["mask_cost_cond_q_KB_S"] = 2 * a.get("mask_bits_cond_q", 0.0) / 8 / 1e3
    for v in ("V2", "V3", "V4", "V4f10", "V4f01"):
        if v in rep:
            for k in list(rep[v].keys()):
                if k.startswith("dS_KB_"):
                    rep[v][k.replace("dS_KB_", "dS_KB_withmask_")] = rep[v][k] + rep["mask_cost_cond_q_KB_S"]
    rep["ideal_soft_gain_KB_S_pred"] = a["gain_soft_S_bits"] / 8 / 1e3
    rep["ideal_soft_gain_all_KB_S_pred"] = a["gain_all_S_bits"] / 8 / 1e3
    rep["v1_det_gain_KB_S_pred_sel"] = a["v1_det_gain_S_bits_pred"] / 8 / 1e3
    json.dump(rep, open(os.path.join(outd, "score.json"), "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 0.765)
    else:
        score(sys.argv[2], sys.argv[3])
