#!/usr/bin/env python3
"""Slot 29: offline analysis of the MLP up projection on dumped rows (row29 dump).

  python -I analyse.py <dumpdir> [--pred out.bin --rank 16 --train-frac 0.5]

1. Decode the up arenas (qmat.h G8 dense format) and reproduce every dumped relu^2 code exactly.
2. Oracle density per layer.
3. Exact (bit-exact) pruning bounds: progressive chunked evaluation with per-chunk Cauchy-Schwarz / L1 bounds,
   input dims permuted by mean |activation| (a free offline relayout); reports MAC fraction needed.
4. Approximate predictor: covariance-whitened rank-r factorisation of W (fit on the first half of rows), score
   z_o = (pred dot_o * sign_o - T_o) / sigma_o; recall of active units / of code energy vs kept fraction on held-out rows.
   Optionally writes the predictor (P: r x 192, U: 1024 x r, b: 1024) for row29 `lr` mode.
"""
import os
import sys

import numpy as np


def read_arenas(path):
    out = {}
    with open(path, "rb") as f:
        while True:
            h = f.read(32)
            if len(h) < 32:
                break
            l, d_out, d_in, stride, nchunk, gr, ng, rp = np.frombuffer(h, "<i4")
            s_next = np.frombuffer(f.read(4), "<f4")[0]
            nb = int(np.frombuffer(f.read(8), "<u8")[0])
            buf = np.frombuffer(f.read(nb), np.uint8)
            assert gr == 8 and d_in == 192 and nchunk == 6
            gb = 32 + 32 + nchunk * 8 * 32
            assert nb == ng * gb
            W = np.zeros((rp, stride), np.int8)
            corr = np.zeros(rp, np.int32)
            scale = np.zeros(rp, np.float32)
            for g in range(ng):
                b = buf[g * gb:(g + 1) * gb]
                corr[g * 8:(g + 1) * 8] = b[:32].view("<i4")
                scale[g * 8:(g + 1) * 8] = b[32:64].view("<f4")
                w = b[64:].view(np.int8).reshape(nchunk, 8, 32)
                for c in range(nchunk):
                    W[g * 8:(g + 1) * 8, 32 * c:32 * c + 32] = w[c]
            out[int(l)] = dict(W=W[:d_out, :d_in].astype(np.int32), corr=corr[:d_out], scale=scale[:d_out],
                               s_next=np.float32(s_next))
    return out


def read_dump(path):
    rec = np.dtype([("l", "u1"), ("q5", "u1", (192,)), ("q", "u1", (1024,))])
    return np.fromfile(path, dtype=rec)


def relu2q(y, s):
    y = np.maximum(y, np.float32(0))
    t = (y * y).astype(np.float32) / s
    t = np.minimum(t.astype(np.float32), np.float32(127))
    return np.rint(t).astype(np.int32)


def main():
    d = sys.argv[1]
    av = sys.argv[2:]
    opt = dict(pred=None, rank=16, train_frac=0.5, pd=None, m=64)
    while av:
        k = av.pop(0).lstrip("-").replace("-", "_")
        v = av.pop(0)
        opt[k] = type(opt[k])(v) if opt.get(k) is not None else v
    A = read_arenas(os.path.join(d, "arena.bin"))
    D = read_dump(os.path.join(d, "mlp.bin"))
    print("layers", sorted(A), "dumped rows", len(D))
    pred_out = []
    pd_out = []
    tot = dict(mac_cs=0.0, mac_l1=0.0, n=0)
    for l in sorted(A):
        a = A[l]
        R = D[D["l"] == l]
        if len(R) == 0:
            continue
        qa = R["q5"].astype(np.int32) - 128          # signed int8 activations
        dot = qa @ a["W"].T                            # exact int32 dot
        assert np.array_equal(R["q5"].astype(np.int64) @ a["W"].T.astype(np.int64) - a["corr"], dot), "corr mismatch"
        y = (a["scale"][None, :] * dot.astype(np.float32)).astype(np.float32)
        q = relu2q(y, a["s_next"])
        ok = np.array_equal(q, R["q"].astype(np.int32))
        act = R["q"] > 0
        dens = act.mean()
        # threshold in dot units: active iff sign*dot > T (exact check below)
        sgn = np.sign(a["scale"]).astype(np.int32)
        T = np.sqrt(0.5 * float(a["s_next"])) / np.abs(a["scale"].astype(np.float64))
        sd = dot * sgn[None, :]
        viol = ((sd > T[None, :] * 1.0001) != act) & (np.abs(sd - T[None, :]) > 1e-3 * T[None, :] + 1)
        # ---- exact progressive bounds, dims permuted by mean |qa| (descending), 6 chunks of 32
        perm = np.argsort(-np.abs(qa).mean(0))
        Wp = a["W"][:, perm] * sgn[:, None]
        qp = qa[:, perm]
        nC = 6
        wn = np.stack([np.sqrt((Wp[:, 32 * c:32 * c + 32] ** 2).sum(1)) for c in range(nC)], 1)  # 1024 x 6
        wmax = np.stack([np.abs(Wp[:, 32 * c:32 * c + 32]).max(1) for c in range(nC)], 1)
        xn = np.stack([np.sqrt((qp[:, 32 * c:32 * c + 32].astype(np.float64) ** 2).sum(1)) for c in range(nC)], 1)  # N x 6
        x1 = np.stack([np.abs(qp[:, 32 * c:32 * c + 32]).sum(1) for c in range(nC)], 1)
        part = np.zeros(dot.shape, np.float64)
        alive = np.ones(dot.shape, bool)
        mac_cs = np.zeros(len(R))
        for c in range(nC):
            # cost: alive units compute chunk c
            mac_cs += alive.sum(1) * 32
            part += qp[:, 32 * c:32 * c + 32] @ Wp[:, 32 * c:32 * c + 32].T
            if c < nC - 1:
                rest_cs = xn[:, c + 1:] @ wn[:, c + 1:].T
                rest_l1 = x1[:, c + 1:] @ wmax[:, c + 1:].T
                ub = part + np.minimum(rest_cs, rest_l1)
                alive &= ub > T[None, :]
        assert not (act & ~alive).any(), "bound killed an active unit"
        frac_cs = mac_cs.mean() / (1024 * 192)
        # ---- approximate whitened low-rank predictor
        n = len(R)
        ntr = int(n * opt["train_frac"])
        X = qa[:ntr].astype(np.float64)
        mu = X.mean(0)
        C = np.cov(X.T) + np.outer(mu, mu)              # second moment (no centring: affine bias handled by b)
        ev, evec = np.linalg.eigh(C + 1e-6 * np.eye(192))
        Ch = evec @ np.diag(np.sqrt(np.maximum(ev, 1e-9))) @ evec.T
        Chi = evec @ np.diag(1 / np.sqrt(np.maximum(ev, 1e-9))) @ evec.T
        Ws = (a["W"] * sgn[:, None]).astype(np.float64)  # sign-folded: active iff Ws.qa > T
        Uu, S, Vt = np.linalg.svd(Ws @ Ch, full_matrices=False)
        res = []
        for r in (8, 16, 32):
            Ar = Uu[:, :r] * S[:r]                      # 1024 x r
            Br = Vt[:r] @ Chi                           # r x 192
            pr = (qa.astype(np.float64) @ Br.T) @ Ar.T  # N x 1024
            e = sd[:ntr] - pr[:ntr]
            sig = e.std(0) + 1e-6
            z = (pr - T[None, :]) / sig[None, :]
            zt, at, qt = z[ntr:], act[ntr:], R["q"][ntr:].astype(np.float64)
            line = []
            for f in (0.15, 0.2, 0.25, 0.3, 0.4):
                k = int(round(f * 1024))
                thr = np.partition(zt, 1024 - k, axis=1)[:, 1024 - k][:, None]
                keep = zt >= thr
                rec = (keep & at).sum() / max(at.sum(), 1)
                erec = (qt ** 2 * keep).sum() / max((qt ** 2).sum(), 1)
                line.append("f%.2f rec %.4f e%.4f" % (f, rec, erec))
            res.append("r%d: " % r + " | ".join(line))
            if opt["pred"] and r == opt["rank"]:
                # row29 lr mode: s_o = U_o . (P xq) + b_o with xq = q5 - 128 ; ranks by z
                P = Br.astype(np.float32)
                U = (Ar / sig[:, None]).astype(np.float32)
                b = (-T / sig).astype(np.float32)
                pred_out.append((P, U, b))
        # ---- static-dims predictor: the first m dims of a fixed permutation (by mean |qa| on the training half),
        # contiguous in a relaid-out dense arena; kept units then finish over the remaining 192-m dims only.
        permS = np.argsort(-np.abs(qa[:ntr]).mean(0))
        WsfS = (a["W"] * sgn[:, None])[:, permS]
        qS = qa[:, permS]
        for m in (48, 64, 96):
            part = qS[:, :m] @ WsfS[:, :m].T
            e = (sd - part)[:ntr]
            sig = e.std(0) + 1e-6
            z = (part + e.mean(0)[None, :] - T[None, :]) / sig[None, :]
            zt, at, qt = z[ntr:], act[ntr:], R["q"][ntr:].astype(np.float64)
            line = []
            for z0 in (-3.0, -2.5, -2.0, -1.5):
                keep = zt >= z0
                rec = (keep & at).sum() / max(at.sum(), 1)
                erec = (qt ** 2 * keep).sum() / max((qt ** 2).sum(), 1)
                cost = m / 192 + keep.mean() * (192 - m) / 192
                line.append("z%.1f kept %.3f rec %.4f e%.5f cost %.3f" % (z0, keep.mean(), rec, erec, cost))
            res.append("sz%d: " % m + " | ".join(line))
        # ---- partial-dims predictor: exact partial dot over the m largest-|qa| dims of each row (a column
        # gather, cost m/192 of dense), z = (partial - T) / sigma_rest; then the kept units finish exactly.
        ordr = np.argsort(-np.abs(qa), axis=1)
        Wsf = (a["W"] * sgn[:, None])
        for m in (32, 48, 64, 96):
            sel = ordr[:, :m]
            mask = np.zeros(qa.shape, bool)
            np.put_along_axis(mask, sel, True, axis=1)
            part = (qa * mask) @ Wsf.T
            e = (sd - part)[:ntr]
            sig = e.std(0) + 1e-6
            mu_e = e.mean(0)
            z = (part + mu_e[None, :] - T[None, :]) / sig[None, :]
            zt, at, qt = z[ntr:], act[ntr:], R["q"][ntr:].astype(np.float64)
            line = []
            for f in (0.15, 0.2, 0.25, 0.3, 0.4):
                k = int(round(f * 1024))
                thr = np.partition(zt, 1024 - k, axis=1)[:, 1024 - k][:, None]
                keep = zt >= thr
                rec = (keep & at).sum() / max(at.sum(), 1)
                erec = (qt ** 2 * keep).sum() / max((qt ** 2).sum(), 1)
                line.append("f%.2f rec %.4f e%.4f" % (f, rec, erec))
            res.append("pd%d: " % m + " | ".join(line))
            # global z threshold (variable count per row)
            line = []
            for z0 in (-3.0, -2.5, -2.0, -1.5):
                keep = zt >= z0
                rec = (keep & at).sum() / max(at.sum(), 1)
                erec = (qt ** 2 * keep).sum() / max((qt ** 2).sum(), 1)
                line.append("z%.1f kept %.3f rec %.4f e%.5f" % (z0, keep.mean(), rec, erec))
            res.append("pz%d: " % m + " | ".join(line))
            if opt["pd"] is not None and m == opt["m"]:
                pd_out.append((Wsf.astype(np.int8), mu_e.astype(np.float32), sig.astype(np.float32), T.astype(np.float32)))
        print("L%02d rows %d reproduce %s viol %d density %.4f | exact-bound MAC frac %.3f" % (l, n, ok, int(viol.sum()), dens, frac_cs))
        for s_ in res:
            print("     " + s_)
        tot["mac_cs"] += frac_cs
        tot["n"] += 1
    print("mean exact-bound MAC fraction %.3f" % (tot["mac_cs"] / max(tot["n"], 1)))
    if opt["pd"]:
        with open(opt["pd"], "wb") as f:
            f.write(np.array([len(pd_out), opt["m"]], "<i4").tobytes())
            for W_, mu_, sg_, T_ in pd_out:
                f.write(W_.tobytes()); f.write(mu_.tobytes()); f.write(sg_.tobytes()); f.write(T_.tobytes())
        print("wrote", opt["pd"])
    if opt["pred"]:
        with open(opt["pred"], "wb") as f:
            f.write(np.array([len(pred_out), opt["rank"]], "<i4").tobytes())
            for P, U, b in pred_out:
                f.write(P.tobytes()); f.write(U.tobytes()); f.write(b.tobytes())
        print("wrote", opt["pred"])


if __name__ == "__main__":
    main()
