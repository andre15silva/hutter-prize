#!/usr/bin/env python3
"""Q2: what a modified weight set changed relative to the shipped 2.0 weights, tensor by tensor,
and what the modified weights cost in the *unchanged* 2.0 container format.

  python -I q2_compare.py <upstream 2.0 root> <q1/decoded.npz> <other.raw> <out dir> <tag> [<other2.raw>]

other.raw: FX2TFW01 dump of the other weight set (e.g. `tf1_np_codec dump` of the 3.1 container).
The free unit orders of the two sets differ; units are matched by row similarity first.
Writes <out>/<tag>_diff.tsv, <out>/<tag>.np2.c5 (the other weights as a 2.0-format NP2
container), <out>/<tag>.npz and <out>/<tag>.raw (its decoded tensors, stored order).
other2.raw: optional second dump compared with other.raw (same network, any unit order).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import np2lib  # noqa: E402
from q1_report import category  # noqa: E402

GRID = np.array([0, 2, 4, 7])


def eff(q: np.ndarray, scale_bits: np.ndarray) -> np.ndarray:
    return q.reshape(q.shape[0], -1).astype(np.float64) * np2lib.bf16_to_f32(scale_bits).astype(np.float64)[:, None]


def main() -> None:
    up, npz, raw, out, tag = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    npc, wc = np2lib.load_upstream(up)
    a = np2lib.load_npz(npc, npz)
    b = np2lib.read_raw(npc, raw)
    assert [e.name for e in a] == [e.name for e in b], "tensor names differ"
    assert all(x.a.shape == y.a.shape and x.code == y.code for x, y in zip(a, b)), "shapes differ"
    a2, moved, worst = np2lib.align_units(npc, a, b)
    print("%d tensors; unit order differs in %d of the groups; smallest matched row similarity %.4f" % (len(a), moved, worst))
    ix = np2lib.index(a2)
    kimi = [int(x) for x in a[ix["config.kimi"]].a.reshape(-1)]
    rows = []
    hist_old = np.zeros(15, dtype=np.int64)
    hist_new = np.zeros(15, dtype=np.int64)
    trans = np.zeros((15, 15), dtype=np.int64)
    for x, y in zip(a2, b):
        d = dict(name=x.name, category=category(x.name, kimi), params=int(x.a.size))
        if x.name.endswith(".weight.q"):
            qa = x.m2().astype(np.int64)
            qb = y.m2().astype(np.int64)
            sa = a2[ix[x.name[:-2] + ".scale"]].a
            sb = b[ix[x.name[:-2] + ".scale"]].a
            wa, wb = eff(qa, sa), eff(qb, sb)
            d.update(kind="int4", changed=float((qa != qb).mean()), zero_old=float((qa == 0).mean()), zero_new=float((qb == 0).mean()),
                     offgrid_old=float((~np.isin(np.abs(qa), GRID)).mean()), offgrid_new=float((~np.isin(np.abs(qb), GRID)).mean()),
                     relerr_q=float(np.linalg.norm(qb - qa) / max(np.linalg.norm(qa), 1e-30)),
                     relerr_w=float(np.linalg.norm(wb - wa) / max(np.linalg.norm(wa), 1e-30)),
                     norm_ratio=float(np.linalg.norm(wb) / max(np.linalg.norm(wa), 1e-30)),
                     cos=float((wa * wb).sum() / max(np.linalg.norm(wa) * np.linalg.norm(wb), 1e-30)),
                     sq_old=float((wa ** 2).sum()), sq_err=float(((wb - wa) ** 2).sum()),
                     rows_zero_old=int((~qa.any(axis=1)).sum()), rows_zero_new=int((~qb.any(axis=1)).sum()))
            hist_old += np.bincount(qa.reshape(-1) + 7, minlength=15)
            hist_new += np.bincount(qb.reshape(-1) + 7, minlength=15)
            trans += np.bincount((qa.reshape(-1) + 7) * 15 + qb.reshape(-1) + 7, minlength=225).reshape(15, 15)
        elif x.code == wc.DTYPE_BF16_BITS or x.code == wc.DTYPE_FLOAT32:
            fa = (np2lib.bf16_to_f32(x.a) if x.code == wc.DTYPE_BF16_BITS else x.a).astype(np.float64).reshape(-1)
            fb = (np2lib.bf16_to_f32(y.a) if y.code == wc.DTYPE_BF16_BITS else y.a).astype(np.float64).reshape(-1)
            if x.name.startswith("rope.s") or x.name.startswith("rope.c"):
                d.update(kind="table", changed=float((fa != fb).mean()))
            else:
                nz = np.abs(fa) > 1e-20     # leaves out zeros and the denormal marker rows of dead KDA key dims
                rel = np.abs(fb[nz] - fa[nz]) / np.abs(fa[nz]) if nz.any() else np.zeros(1)
                d.update(kind="float", changed=float((x.a.reshape(-1) != y.a.reshape(-1)).mean()), max_rel=float(rel.max()),
                         mean_rel=float(rel.mean()), relerr_w=float(np.linalg.norm(fb - fa) / max(np.linalg.norm(fa), 1e-30)))
        else:
            d.update(kind="int", changed=float((x.a.reshape(-1) != y.a.reshape(-1)).mean()))
        rows.append(d)
    keys = ["name", "category", "kind", "params", "changed", "zero_old", "zero_new", "offgrid_old", "offgrid_new", "relerr_q", "relerr_w",
            "norm_ratio", "cos", "rows_zero_old", "rows_zero_new", "max_rel", "mean_rel"]
    with open(os.path.join(out, tag + "_diff.tsv"), "w") as f:
        f.write("\t".join(keys) + "\n")
        for d in rows:
            f.write("\t".join(("%.6f" % d[k] if isinstance(d.get(k), float) else str(d.get(k, ""))) for k in keys) + "\n")

    I = [d for d in rows if d["kind"] == "int4"]
    n = sum(d["params"] for d in I)
    print("\n### int4 weights: %s in %d tensors" % (f"{n:,}", len(I)))
    print("changed: %.2f %%; zeros %.2f %% -> %.2f %%; off the {0,2,4,7} set %.2f %% -> %.2f %%; all-zero rows %d -> %d"
          % (100 * sum(d["changed"] * d["params"] for d in I) / n, 100 * hist_old[7] / n, 100 * hist_new[7] / n,
             100 * sum(d["offgrid_old"] * d["params"] for d in I) / n, 100 * sum(d["offgrid_new"] * d["params"] for d in I) / n,
             sum(d["rows_zero_old"] for d in I), sum(d["rows_zero_new"] for d in I)))
    print("value histogram old (q=-7..7, %): " + " ".join("%.2f" % (100 * v / n) for v in hist_old))
    print("value histogram new (q=-7..7, %): " + " ".join("%.2f" % (100 * v / n) for v in hist_new))
    print("order-0 entropy of all int4 symbols: %.4f -> %.4f bits/weight" % (np2lib.h0_bits(hist_old) / n, np2lib.h0_bits(hist_new) / n))
    ao = np.abs(np.arange(15) - 7)
    print("\ntransitions by magnitude, per cent of all weights (rows: old |q| 0..7, columns: new |q| 0..7; sign flips: %.4f %%)"
          % (100 * sum(trans[i, j] for i in range(15) for j in range(15) if (i - 7) * (j - 7) < 0) / n))
    print("| old \\ new | " + " | ".join(str(j) for j in range(8)) + " |")
    print("|---|" + "---:|" * 8)
    for i in range(8):
        print("| %d | " % i + " | ".join("%.2f" % (100 * trans[ao == i][:, ao == j].sum() / n) for j in range(8)) + " |")
    dq = np.zeros(15, dtype=np.int64)
    for i in range(15):
        for j in range(15):
            dq[abs(i - j)] += trans[i, j]
    print("\n|new - old| in quantiser steps, per cent of weights: " + " ".join("%d: %.3f" % (k, 100 * dq[k] / n) for k in range(15) if dq[k]))

    print("\n### relative change of the effective weights (q x row scale), Frobenius, by category\n")
    print("| category | weights | changed | zeros old -> new | rel. error | norm ratio | cosine |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    cats = {}
    for d in I:
        c = cats.setdefault(d["category"], dict(n=0, ch=0.0, zo=0.0, zn=0.0, so=0.0, se=0.0, cs=0.0, nr=0.0))
        c["n"] += d["params"]
        c["ch"] += d["changed"] * d["params"]
        c["zo"] += d["zero_old"] * d["params"]
        c["zn"] += d["zero_new"] * d["params"]
        c["so"] += d["sq_old"]
        c["se"] += d["sq_err"]
        c["cs"] += d["cos"] * d["params"]
        c["nr"] += d["norm_ratio"] * d["params"]
    for k, c in sorted(cats.items(), key=lambda kv: -kv[1]["n"]):
        print("| %s | %s | %.1f %% | %.1f -> %.1f %% | %.3f | %.3f | %.4f |" % (k, f"{c['n']:,}", 100 * c["ch"] / c["n"], 100 * c["zo"] / c["n"],
              100 * c["zn"] / c["n"], (c["se"] / c["so"]) ** 0.5, c["nr"] / c["n"], c["cs"] / c["n"]))
    re_all = np.array([d["relerr_w"] for d in I])
    print("\nper-tensor relative error of the effective int4 weights: min %.3f, median %.3f, max %.3f" % (re_all.min(), np.median(re_all), re_all.max()))
    F = [d for d in rows if d["kind"] == "float"]
    for sel, lab in ((lambda d: d["name"].endswith(".weight.scale"), "row scales (bf16)"),
                     (lambda d: "quantize_" in d["name"], "activation-quantiser scales"),
                     (lambda d: not d["name"].endswith(".scale"), "f32 tensors")):
        S = [d for d in F if sel(d)]
        if S:
            print("%s: %d tensors, %s values, changed %.1f %%, largest relative change %.4f, mean %.5f"
                  % (lab, len(S), f"{sum(d['params'] for d in S):,}", 100 * sum(d["changed"] * d["params"] for d in S) / sum(d["params"] for d in S),
                     max(d["max_rel"] for d in S), sum(d["mean_rel"] * d["params"] for d in S) / sum(d["params"] for d in S)))
    U = [d["name"] for d in rows if d["changed"] == 0]
    print("unchanged tensors: %d of %d (e.g. %s)" % (len(U), len(rows), ", ".join(U[:6])))

    if len(sys.argv) > 6:
        c = np2lib.read_raw(npc, sys.argv[6])
        c2, mv, w = np2lib.align_units(npc, c, b)
        same = sum(x.a.tobytes() == y.a.tobytes() for x, y in zip(c2, b))
        diffw = sum(int((x.a != y.a).sum()) for x, y in zip(c2, b) if x.name.endswith(".weight.q"))
        print("\nsecond dump %s vs %s after matching units: %d of %d tensors identical; %d int4 weights differ"
              % (sys.argv[6], raw, same, len(b), diffw))

    if os.path.exists(os.path.join(out, tag + ".np2.c5")):
        print("\n%s exists, not rewritten" % os.path.join(out, tag + ".np2.c5"))
        return
    blob, K, perm, _ = np2lib.encode_np2(npc, b, k=True, fw=True)
    p = os.path.join(out, tag + ".np2.c5")
    open(p, "wb").write(blob)
    back = npc.read_container(p)
    assert all(x.same(y) for x, y in zip(back, perm)), "read back differs"
    np2lib.save_npz(perm, os.path.join(out, tag + ".npz"))
    npc.write_raw(perm, os.path.join(out, tag + ".raw"))
    print("\nthe other weights in the unchanged 2.0 NP2 format: %s, %d B (shipped 2.0 weights: 3,744,629 B), sha256 %s, read back identical"
          % (p, len(blob), np2lib.sha256(blob)))


if __name__ == "__main__":
    main()
