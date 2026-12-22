#!/usr/bin/env python3
"""stats98.py (slot 98): CPU screen of the KDA-gate GL(64) gauge fix and of rank truncation on b80w_fin.

--phase prep:  build the latent b80w_fin model on CPU (cpu31 reference kernels), collect the gate input covariance
               C_x (int8-quantised input, 192x192), the bottleneck covariance and a sample of bottleneck activations
               on documents of --cshards; input-whitened SVD energy of W = D U per gate; build every variant
               (re-rounded control, 4 gauges x requantisation densities, float gauges, rank truncations) and save
               them to <out>/variants.npz (+ <out>/prep.json).
--phase eval:  paired forward-only loss of the CE variants on held-out documents (--eshards), every gate weight set
               explicitly (weight quantiser bypassed for the 48 gate matrices; all other layers keep round-to-nearest).
Run from $HP_T3/tree inside hp_train_env (see cpu98.sbatch).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/31/harness/explore31")
import cpu31  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g98lib as G  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--phase", choices=["prep", "eval"], required=True)
ap.add_argument("--cfg", required=True)
ap.add_argument("--state", required=True)
ap.add_argument("--qrow", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ctokens", type=int, default=60000)
ap.add_argument("--etokens", type=int, default=100000)
ap.add_argument("--cshards", default="0,1")
ap.add_argument("--eshards", default="10,11,12,13")
ap.add_argument("--nshards", type=int, default=20)
ap.add_argument("--maxlen", type=int, default=16384)
ap.add_argument("--batch-rows", type=int, default=4096)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--bytes-cs", default="1.0,1.1,1.2,1.3,1.45,1.6,1.8,2.0")
ap.add_argument("--ce-cs", default="1.0,1.3")
ap.add_argument("--ctl-cs", default="1.0,1.2,1.45,1.8")
ap.add_argument("--ranks", default="48,32,16")
ap.add_argument("--hsample", type=int, default=32768)
ap.add_argument("--requant-only", action="store_true", help="CE only for base, noact and the requantised variants")
a = ap.parse_args()
torch.set_num_threads(a.threads)
os.makedirs(a.out, exist_ok=True)
t0 = time.time()


def log(*x):
    print("[%6.0f s]" % (time.time() - t0), *x, flush=True)


raw, cfg = cpu31.build(a.cfg, a.state, a.qrow)
gates = [(n, m) for n, m in raw.named_modules() if isinstance(m, cpu31.PM.LowRankCastedLinear)]
assert len(gates) == 24, len(gates)
GN = [n for n, _ in gates]


def scale_of(qm):
    sc = qm.scale.view(-1).to(qm.quant.scale_dtype).float()
    if qm.quant.epsilon is not None:
        sc = torch.sign(sc) * sc.abs().clamp_min(qm.quant.epsilon)
    return sc.double().numpy()


TODAY = {}
with torch.no_grad():
    for n, m in gates:
        d = {}
        for side in ("up", "down"):
            lin = getattr(m, side)
            q = lin.quantize_weight(lin.weight, initialize_scales_steps=None, return_ints=True)
            d["q" + side] = q.numpy().astype(np.int8)
            d["s" + side] = scale_of(lin.quantize_weight)
            d["a" + side] = float(scale_of(lin.quantize_activation)[0])
        d["U"] = d["qup"].astype(np.float64) * d["sup"][:, None]
        d["D"] = d["qdown"].astype(np.float64) * d["sdown"][:, None]
        TODAY[n] = d

from tft import runner as tftrun  # noqa: E402
loader = tftrun.make_data_loader(1, torch.device("cpu"), 0, 1)
lens = np.diff(loader._doc_rows)
order = np.random.default_rng(31).permutation(len(lens))
order = order[lens[order] <= a.maxlen]
V = loader._vocabulary_size


def docs_of(shards):
    out = []
    for sh in [int(x) for x in shards.split(",")]:
        out += list(order[sh::a.nshards])
    return out


def make_batch(docs):
    parts = [loader.zeilen(int(d)) for d in docs]
    L = sum(len(p[0]) for p in parts)
    it = torch.zeros((1, L), dtype=torch.int64)
    ot = torch.zeros((1, L), dtype=torch.int64)
    lm = torch.zeros((1, L), dtype=torch.bool)
    pr = torch.zeros((1, L, V), dtype=torch.float16)
    b = [0]
    pos = 0
    for eingabe, ziel, ziel_tok, bewerte, src, prior in parts:
        n = len(eingabe)
        it[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(eingabe))
        ot[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(ziel_tok))
        lm[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(bewerte))
        ps = np.where(prior >= 0, prior - 1, -1)
        ok = ps >= 0
        blk = np.asarray(loader._priors[np.where(ok, ps, 0)])
        if not ok.all():
            blk = np.array(blk, copy=True)
            blk[~ok] = loader._prior0_np
        pr[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(blk))
        pos += n
        b.append(pos)
    return dict(input_tokens=it, output_tokens=ot, loss_mask=lm, priors=pr,
                cumulative_sequence_lengths=torch.tensor([b], dtype=torch.int32))


def batches(docs):
    cur, L = [], 0
    for d in docs:
        n = int(lens[d])
        if L + n > a.batch_rows and cur:
            yield cur
            cur, L = [], 0
        cur.append(d)
        L += n
    if cur:
        yield cur


VP = os.path.join(a.out, "variants.npz")

# =====================================================================================================  prep
if a.phase == "prep":
    CX = {n: 0 for n in GN}
    CH = {n: 0 for n in GN}
    HS = {n: [] for n in GN}
    NH = {n: 0 for n in GN}
    ON = {"on": False}

    def mk_hook(n):
        def fhook(mod, inp, outp):
            if not ON["on"]:
                return
            x = mod.quantize_activation(inp[0], initialize_scales_steps=None, return_ints=False)
            x2 = x.reshape(-1, x.shape[-1]).double()
            h2 = outp.reshape(-1, outp.shape[-1]).double()
            CX[n] = CX[n] + x2.T @ x2
            CH[n] = CH[n] + h2.T @ h2
            if NH[n] < a.hsample:
                HS[n].append(h2[: a.hsample - NH[n]].float().numpy())
                NH[n] += min(h2.shape[0], a.hsample - NH[n])
        return fhook

    hooks = [m.up.register_forward_hook(mk_hook(n)) for n, m in gates]
    ns = nrows = 0
    lsum = 0.0
    with torch.no_grad():
        for docs in batches(docs_of(a.cshards)):
            mb = make_batch(docs)
            ON["on"] = True
            lsum += float(raw(**mb, override_window_size=None).item())
            ON["on"] = False
            ns += int(mb["loss_mask"].sum())
            nrows += int(mb["input_tokens"].shape[1])
            if ns >= a.ctokens:
                break
    for h in hooks:
        h.remove()
    log("collection: %d scored tokens, %d rows, base %.5f bits/token on them" % (ns, nrows, lsum / ns / math.log(2)))
    Cx = {n: (CX[n] / nrows).numpy() for n in GN}
    Ch = {n: (CH[n] / nrows).numpy() for n in GN}
    Hs = {n: np.concatenate(HS[n], 0).astype(np.float64) for n in GN}

    # ---- SVD energy (input-whitened and plain) of W = D U
    rep = {"collect": dict(scored=ns, rows=nrows, bits=lsum / ns / math.log(2)), "svd": {}}
    sq = {}
    for n in GN:
        w, Vv = np.linalg.eigh(Cx[n])
        w = np.maximum(w, w.max() * 1e-8)
        sq[n] = ((Vv * np.sqrt(w)) @ Vv.T, (Vv / np.sqrt(w)) @ Vv.T)
        W = TODAY[n]["D"] @ TODAY[n]["U"]
        e = {}
        for tag, M in (("white", W @ sq[n][0]), ("plain", W)):
            s = np.linalg.svd(M, compute_uv=False)[:64]
            c = np.cumsum(s ** 2) / (s ** 2).sum()
            e[tag] = {str(k): float(c[k - 1]) for k in (8, 16, 24, 32, 48, 64)}
            e[tag + "_cond"] = float(s[0] / s[63]) if s[63] > 0 else float("inf")
        rep["svd"][n] = e
        log("svd %-48s white top16 %.4f top32 %.4f top48 %.4f | plain top32 %.4f | cond %.3g" % (
            n, e["white"]["16"], e["white"]["32"], e["white"]["48"], e["plain"]["32"], e["white_cond"]))
    for k in ("16", "32", "48"):
        for fam in ("forget", "output"):
            v = [rep["svd"][n]["white"][k] for n in GN if fam in n]
            log("svd white top%s %s gates: mean %.4f min %.4f max %.4f" % (k, fam, np.mean(v), np.min(v), np.max(v)))

    # ---- per-family scale density of today's codes: k = |s| / rms(row of dequantised weights)
    def kfam(side):
        r = []
        for n in GN:
            W = TODAY[n]["U" if side == "up" else "D"]
            rms = np.sqrt((W * W).mean(1))
            ok = rms > 0
            r.append(np.abs(TODAY[n]["s" + side])[ok] / rms[ok])
        return float(np.median(np.concatenate(r)))
    kU, kD = kfam("up"), kfam("down")
    rep["k"] = dict(up=kU, down=kD)
    log("today's step / row rms (median): up %.4f, down %.4f" % (kU, kD))

    def act_scale(n, A):
        """static int8 scale of the bottleneck in a new basis: the 99.9th percentile of |h| keeps its place"""
        h = Hs[n]
        hp = h @ A.T
        s0 = TODAY[n]["adown"]
        s = s0 * np.quantile(np.abs(hp), 0.999) / np.quantile(np.abs(h), 0.999)
        sb, _ = G.bf16(s)
        clip0 = float((np.abs(h) / s0 > 127.5).mean())
        clip1 = float((np.abs(hp) / float(sb) > 127.5).mean())
        return float(sb), clip0, clip1

    V_ = {}     # flat arrays for the npz
    meta = {"variants": {}, "gates": GN}

    def put(vname, n, key, arr):
        if isinstance(arr, np.ndarray) and arr.dtype == np.float64 and arr.ndim == 2 and key in ("Ue", "De"):
            arr = arr.astype(np.float32)
        V_["%s|%s|%s" % (vname, n, key)] = arr

    def add_variant(vname, info, per_gate):
        if a.requant_only and info.get("kind") in ("trunc", "gauge_float", "gauge_float_noact"):
            info["ce"] = False
            info.pop("check", None)
        meta["variants"][vname] = info
        for n, d in per_gate.items():
            for k, v in d.items():
                put(vname, n, k, v)

    # float/eval variants: per gate Ue, De (float64), act ('none' -> disabled, else the scale)
    base = {n: dict(Ue=TODAY[n]["U"], De=TODAY[n]["D"], act=np.array(TODAY[n]["adown"])) for n in GN}
    add_variant("base", dict(ce=True, kind="base"), base)
    add_variant("noact", dict(ce=True, kind="noact"),
                {n: dict(Ue=TODAY[n]["U"], De=TODAY[n]["D"], act=np.array(-1.0)) for n in GN})
    ranks = [int(x) for x in a.ranks.split(",")]
    trunc_err = {}
    for r in ranks:
        for sel, tag in (("", ""), ("forget", "f"), ("output", "o")):
            if sel and r != 32:
                continue
            pg = {}
            errs = []
            for n in GN:
                U, D = TODAY[n]["U"], TODAY[n]["D"]
                if sel and sel not in n:
                    pg[n] = dict(Ue=U, De=D, act=np.array(-1.0))
                    continue
                S, Si = sq[n]
                Uu, s, Vt = np.linalg.svd(D @ U @ S, full_matrices=False)
                Ur = np.zeros_like(U)
                Dr = np.zeros_like(D)
                rs = np.sqrt(s[:r])
                Ur[:r] = (rs[:, None] * Vt[:r]) @ Si
                Dr[:, :r] = Uu[:, :r] * rs[None, :]
                errs.append(G.out_err(Dr @ Ur, D @ U, Cx[n]))
                pg[n] = dict(Ue=Ur, De=Dr, act=np.array(-1.0))
            nm = "r%d%s" % (r, tag)
            trunc_err[nm] = float(np.mean(errs))
            add_variant(nm, dict(ce=True, kind="trunc", rank=r, sel=sel, out_err=trunc_err[nm]), pg)
            log("truncation %s: mean relative output error %.4f" % (nm, trunc_err[nm]))

    # gauges in float (exact function up to fp, int8 bottleneck at a re-fitted static scale)
    GA = {}
    for kind in ("upiv", "dpiv", "orth", "orthw"):
        GA[kind] = {n: G.gauge(TODAY[n]["U"], TODAY[n]["D"], kind, Cx[n]) for n in GN}
        pg = {}
        clips = []
        fe = []
        for n in GN:
            g = GA[kind][n]
            s, c0, c1 = act_scale(n, g["A"])
            clips.append((c0, c1))
            fe.append(G.out_err(g["D"] @ g["U"], TODAY[n]["D"] @ TODAY[n]["U"], Cx[n]))
            pg[n] = dict(Ue=g["U"], De=g["D"], act=np.array(s))
        c = np.array(clips)
        add_variant(kind + "_float", dict(ce=kind != "orth", kind="gauge_float", gauge=kind,
                                          clip_today=float(c[:, 0].mean()), clip_new=float(c[:, 1].mean()),
                                          float_err=float(np.max(fe))), pg)
        log("gauge %s float: max relative output error %.2e (fp check), bottleneck clip rate %.2e -> %.2e" % (
            kind, np.max(fe), c[:, 0].mean(), c[:, 1].mean()))
        cond = [np.linalg.cond(GA[kind][n]["A"]) for n in GN]
        log("gauge %s: cond(A) median %.3g max %.3g; |U'| max %.3g, |D'| max %.3g (today |U| max %.3g, |D| max %.3g)" % (
            kind, np.median(cond), np.max(cond), max(np.abs(GA[kind][n]["U"]).max() for n in GN),
            max(np.abs(GA[kind][n]["D"]).max() for n in GN), max(np.abs(TODAY[n]["U"]).max() for n in GN),
            max(np.abs(TODAY[n]["D"]).max() for n in GN)))
    add_variant("upiv_float_noact", dict(ce=False, check=True, kind="gauge_float_noact"),
                {n: dict(Ue=GA["upiv"][n]["U"], De=GA["upiv"][n]["D"], act=np.array(-1.0)) for n in GN})

    # requantised families: re-rounded control (no gauge) and the 4 gauges
    bytes_cs = [float(x) for x in a.bytes_cs.split(",")]
    ce_cs = [float(x) for x in a.ce_cs.split(",")]
    ctl_cs = [float(x) for x in a.ctl_cs.split(",")]
    GA["ctl"] = {n: G.gauge(TODAY[n]["U"], TODAY[n]["D"], "none") for n in GN}
    for kind in ("ctl", "upiv", "dpiv", "orth", "orthw"):
        for c in bytes_cs:
            pg = {}
            errs = []
            nst = 0
            same = 0
            for n in GN:
                g = GA[kind][n]
                qU, sU, sbU = G.requant_rows(g["U"], g["mask_U"], c)
                qD, sD, sbD = G.requant_rows(g["D"], g["mask_D"], c)
                if kind == "ctl":
                    same += int((qU == TODAY[n]["qup"]).sum() + (qD == TODAY[n]["qdown"]).sum())
                Ue = G.deq(qU, sU, g["U"], g["mask_U"])
                De = G.deq(qD, sD, g["D"], g["mask_D"])
                errs.append(G.out_err(De @ Ue, TODAY[n]["D"] @ TODAY[n]["U"], Cx[n]))
                act = TODAY[n]["adown"] if kind == "ctl" else act_scale(n, g["A"])[0]
                nst += int(g["mask_U"].sum() + g["mask_D"].sum())
                d = dict(qU=qU, sbU=sbU, qD=qD, sbD=sbD, mU=g["mask_U"], mD=g["mask_D"], Ue=Ue, De=De,
                         act=np.array(act))
                if g["P"] is not None:
                    d["P"] = g["P"]
                pg[n] = d
            nm = "%s_c%g" % (kind, c)
            ce = c in (ctl_cs if kind == "ctl" else ce_cs)
            add_variant(nm, dict(ce=ce, kind="requant", gauge=kind, c=c, out_err=float(np.mean(errs)),
                                 out_err_max=float(np.max(errs)), stored=nst,
                                 same_codes=same / nst if kind == "ctl" else None), pg)
            log("requant %-12s stored %6d weights, mean rel. output error %.4f (max %.4f)%s%s" % (
                nm, nst, np.mean(errs), np.max(errs), "  codes = today %.3f" % (same / nst) if kind == "ctl" else "",
                "  [CE]" if ce else ""))
    for n in GN:
        put("today", n, "qU", TODAY[n]["qup"])
        put("today", n, "qD", TODAY[n]["qdown"])
        put("today", n, "Cx", Cx[n])
    np.savez(VP, **V_)
    rep["meta"] = meta
    json.dump(rep, open(os.path.join(a.out, "prep.json"), "w"), indent=1)
    log("wrote %s (%d arrays) and prep.json" % (VP, len(V_)))
    sys.exit(0)

# =====================================================================================================  eval
rep = json.load(open(os.path.join(a.out, "prep.json")))
meta = rep["meta"]
Z = np.load(VP)
names = ["base"] + [v for v, i in meta["variants"].items() if v != "base" and (i.get("ce") or i.get("check"))]
checks = [v for v in names if meta["variants"][v].get("check")]
log("CE variants (%d): %s" % (len(names), " ".join(names)))
W = {}
for v in names:
    W[v] = {n: (torch.from_numpy(Z["%s|%s|Ue" % (v, n)].astype(np.float32)),
                torch.from_numpy(Z["%s|%s|De" % (v, n)].astype(np.float32)),
                float(Z["%s|%s|act" % (v, n)])) for n in GN}

edocs = docs_of(a.eshards)
first_docs = next(iter(batches(edocs)))
with torch.no_grad():
    l_orig = float(raw(**make_batch(first_docs), override_window_size=None).item())
log("first batch, untouched model: %.6f nats" % l_orig)

# bypass the weight quantiser of the 48 gate matrices; keep a handle on the bottleneck activation quantiser
ACTQ = {}
for n, m in gates:
    for side in ("up", "down"):
        getattr(m, side).quantize_weight.forward = \
            lambda input, initialize_scales_steps=None, return_ints=False: input
    ACTQ[n] = m.down.quantize_activation


def set_variant(v):
    for n, m in gates:
        Ue, De, act = W[v][n]
        m.up.weight.data.copy_(Ue)
        m.down.weight.data.copy_(De)
        if act < 0:
            m.down.quantize_activation = None
        else:
            m.down.quantize_activation = ACTQ[n]
            ACTQ[n].scale.data.fill_(act)


tot = {v: 0.0 for v in names}
per = []
ns_tot = 0
with torch.no_grad():
    for bi, docs in enumerate(batches(edocs)):
        mb = make_batch(docs)
        ns = int(mb["loss_mask"].sum())
        row = []
        for v in names:
            if bi > 0 and meta["variants"].get(v, {}).get("check"):
                row.append(float("nan"))
                continue
            set_variant(v)
            l = float(raw(**mb, override_window_size=None).item())
            tot[v] += l
            row.append(l)
        if bi == 0:
            log("first batch: explicitly set base %.6f nats (untouched %.6f, diff %.2e); checks vs noact: %s" % (
                row[0], l_orig, row[0] - l_orig, "" if not checks else " ".join(
                    "%s %+.2e" % (v, row[k] - row[names.index("noact")]) for k, v in enumerate(names)
                    if meta["variants"].get(v, {}).get("check"))))
        per.append((ns, row))
        ns_tot += ns
        log("scored %d: base %.5f; " % (ns_tot, tot["base"] / ns_tot / math.log(2)) + " ".join(
            "%s %+.5f" % (v, (tot[v] - tot["base"]) / ns_tot / math.log(2)) for v in names[1:]
            if not meta["variants"].get(v, {}).get("check")))
        if ns_tot >= a.etokens:
            break

ns = np.array([p[0] for p in per], dtype=np.float64)
L = np.array([p[1] for p in per])
res = {"scored": int(ns.sum()), "batches": len(ns), "base_bits": float(L[:, 0].sum() / ns.sum() / math.log(2)),
       "delta": {}}


def paired(k, ref):
    d = (L[:, k] - L[:, ref]) / math.log(2)
    m = d.sum() / ns.sum()
    r = d - m * ns
    se = math.sqrt((r ** 2).sum() * len(ns) / (len(ns) - 1)) / ns.sum()
    return m, se


for k, v in enumerate(names[1:], 1):
    if meta["variants"].get(v, {}).get("check"):
        continue
    m, se = paired(k, 0)
    out = {"vs_base": m, "se": se}
    if meta["variants"][v].get("kind") == "trunc":
        m2, se2 = paired(k, names.index("noact"))
        out.update(vs_noact=m2, se_noact=se2)
    res["delta"][v] = out
    log("  %-18s vs base %+.5f (se %.5f)%s" % (v, m, se, "  vs noact %+.5f (se %.5f)" % (
        out["vs_noact"], out["se_noact"]) if "vs_noact" in out else ""))
json.dump(res, open(os.path.join(a.out, "eval.json"), "w"), indent=1)
log("FINAL scored %d, base %.5f bits/token; wrote eval.json" % (ns.sum(), res["base_bits"]))
