#!/usr/bin/env python3
"""Where does a zero-family candidate change the weights?  Per tensor and per category: weights
newly zeroed, by their old |q|; rows newly all-zero (row scale kept); relative Frobenius error.

  python -I q3_why_zero.py <upstream 2.0 root> <decoded.npz> <candidate.raw> <tensors.tsv> <out.tsv>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import np2lib  # noqa: E402


def main() -> None:
    up, npz, raw, ttsv, out = sys.argv[1:6]
    npc, _ = np2lib.load_upstream(up)
    base = np2lib.load_npz(npc, npz)
    cand = np2lib.read_raw(npc, raw)
    # the writer stores the free units in another order: match them to the base by row similarity
    cand, moved, worst = np2lib.align_units(npc, cand, base)
    print("unit groups reordered to match: %d, smallest matched similarity %.4f" % (moved, worst))
    assert [e.name for e in base] == [e.name for e in cand]
    cat = {}
    for l in open(ttsv).read().splitlines()[1:]:
        f = l.split("\t")
        cat[f[2]] = f[-1]
    ix = np2lib.index(base)
    rows = []
    for i, e in enumerate(base):
        if not e.name.endswith(".weight.q"):
            continue
        a, b = e.m2().astype(np.int64), cand[i].m2().astype(np.int64)
        if a.shape != b.shape:
            sys.exit("shape mismatch " + e.name)
        s = np2lib.bf16_to_f32(base[ix[e.name[:-2] + ".scale"]].a).astype(np.float64)
        sc = np2lib.bf16_to_f32(cand[ix[e.name[:-2] + ".scale"]].a).astype(np.float64)
        wa, wb = a * s[:, None], b * sc[:, None]
        nz = (a != 0) & (b == 0)
        other = (a != b) & ~nz
        newrow = (np.abs(b).max(axis=1) == 0) & (np.abs(a).max(axis=1) > 0)
        hist = np.bincount(np.abs(a[nz]), minlength=8)
        rms = np.sqrt((wa ** 2).mean())
        rows.append(dict(name=e.name, cat=cat.get(e.name, "?"), n=a.size, nrows=a.shape[0], zeroed=int(nz.sum()), other=int(other.sum()),
                         newrows=int(newrow.sum()), err2=float(((wb - wa) ** 2).sum()), w2=float((wa ** 2).sum()),
                         hist=hist, rowscale_cv=float(s[s > 0].std() / s[s > 0].mean()) if (s > 0).any() else 0.0,
                         rms=rms))
    tot = sum(r["n"] for r in rows)
    totz = sum(r["zeroed"] for r in rows)
    print("int4 weights %d, newly zeroed %d (%.2f %%), other changes %d, rows newly all-zero %d"
          % (tot, totz, 100 * totz / tot, sum(r["other"] for r in rows), sum(r["newrows"] for r in rows)))
    h = sum(r["hist"] for r in rows)
    print("old |q| of the zeroed weights: " + ", ".join("%d: %.1f %%" % (k, 100 * h[k] / totz) for k in range(1, 8)))
    cats = sorted({r["cat"] for r in rows}, key=lambda c: -sum(r["zeroed"] for r in rows if r["cat"] == c))
    print("\n| category | weights | share zeroed | share of all zeroed | rows newly all-zero / rows | rel. error | zeroed weights with old abs(q) >= 4 |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for c in cats:
        rs = [r for r in rows if r["cat"] == c]
        n = sum(r["n"] for r in rs)
        z = sum(r["zeroed"] for r in rs)
        hh = sum(r["hist"] for r in rs)
        print("| %s | %s | %.1f %% | %.1f %% | %d / %d | %.3f | %.1f %% |"
              % (c, f"{n:,}", 100 * z / n, 100 * z / totz, sum(r["newrows"] for r in rs), sum(r["nrows"] for r in rs),
                 np.sqrt(sum(r["err2"] for r in rs) / sum(r["w2"] for r in rs)), 100 * hh[4:].sum() / max(z, 1)))
    rows.sort(key=lambda r: -r["zeroed"] / r["n"])
    print("\nmost affected tensors (share zeroed, rows newly all-zero, rel. error, row-scale CV):")
    for r in rows[:15]:
        print("  %-45s %-35s %5.1f %%  %4d/%-5d  %.3f  cv %.2f" % (r["name"], r["cat"], 100 * r["zeroed"] / r["n"], r["newrows"], r["nrows"],
                                                             np.sqrt(r["err2"] / r["w2"]), r["rowscale_cv"]))
    with open(out, "w") as f:
        f.write("name\tcategory\tweights\tzeroed\tother_changes\trows\trows_newly_zero\trel_err\trowscale_cv\t" +
                "\t".join("zeroed_q%d" % k for k in range(1, 8)) + "\n")
        for r in rows:
            f.write("%s\t%s\t%d\t%d\t%d\t%d\t%d\t%.5f\t%.4f\t%s\n" % (r["name"], r["cat"], r["n"], r["zeroed"], r["other"], r["nrows"], r["newrows"],
                                                                np.sqrt(r["err2"] / r["w2"]), r["rowscale_cv"],
                                                                "\t".join(str(int(x)) for x in r["hist"][1:])))


if __name__ == "__main__":
    main()
