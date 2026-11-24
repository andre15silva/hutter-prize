#!/usr/bin/env python3
"""Slot 45 M3c: bf16 parent2 vs p2l2x20 strict per content class, from qeval45's per-token files.

m3c_classes.py Q45_OUT_DIR CLS STREAM OUT.json
Rows of the s33-k40 package are mapped to coder-stream offsets: rung document a is k10 document kept40[a], which is
full document kept10[.]; token offsets inside a document are preserved by the cut (slot 33 slice33.py), and package token t is stream byte 13,023,914 + t
(ppmd-bytes.uint8 decoded through vocab-bitmap.u8 equals the stream from there, checked on the whole file).
Every mapped row is checked: the rung's token at `ziel` must equal the stream byte at the mapped offset.
"""
import glob
import json
import math
import sys

import numpy as np

P = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/pkg/"
SHIFT = 13_023_914
PRIM = ["meta", "textstart", "redirect", "pagehead", "unicode", "interlang", "table", "template", "link", "number",
        "rareword", "markup", "prose"]


def load(d, name):
    fs = sorted(glob.glob("%s/tok_%s_r*.npz" % (d, name)))
    z = [np.load(f) for f in fs]
    art = np.concatenate([x["art"] for x in z]); zi = np.concatenate([x["ziel"] for x in z])
    loss = np.concatenate([x["loss"] for x in z]).astype(np.float64) / math.log(2)
    o = np.lexsort((zi, art))
    return art[o], zi[o], loss[o]


def main():
    d, clsf, streamf, out = sys.argv[1:5]
    cls = np.memmap(clsf, np.uint8, mode="r"); stream = np.memmap(streamf, np.uint8, mode="r")
    ab = np.fromfile(P + "neif2-full/pkg/article-boundaries.int32", np.int32).astype(np.int64)
    ab4 = np.fromfile(P + "s33-k40/pkg/article-boundaries.int32", np.int32).astype(np.int64)
    kept = np.load(P + "s33-k40/kept_docs.npy").astype(np.int64)
    kept10 = np.load(P + "s33-k10/kept_docs.npy").astype(np.int64)
    ab10 = np.fromfile(P + "s33-k10/pkg/article-boundaries.int32", np.int32).astype(np.int64)

    def ab10_src(d10, rel, nb10):
        return ab10[d10] + rel      # the cut copies the source range from its stored start (pad included)
    vals = np.nonzero(np.unpackbits(np.fromfile(P + "s33-k40/pkg/vocab-bitmap.u8", np.uint8), bitorder="little"))[0]
    tok4 = np.fromfile(P + "s33-k40/pkg/ppmd-bytes.uint8", np.uint8)
    res = {}
    A = {}
    for name in ("B_strict", "P_float"):
        art, zi, loss = load(d, name)
        # k40 was cut from k10 (kept = k10 doc ids), k10 from the full package; in a cut package doc i starts at
        # token nb[i] = ab[i] except doc 0, which starts at 1 (a pad token sits at 0); the cut copied the source
        # tokens from b_src[d], so doc 0 shifts by one pad per cut
        nb4 = ab4.copy(); nb4[0] = 1
        nb10 = ab10.copy(); nb10[0] = 1
        d10 = kept[art]
        t10 = ab10_src(d10, zi - nb4[art], nb10)
        off = SHIFT + ab[kept10[d10]] + (t10 - nb10[d10])
        ok = vals[tok4[zi]] == stream[off]
        A[name] = (art, zi, loss, off, ok)
        res[name] = {"rows": int(len(art)), "mapped_ok": float(ok.mean()), "bits_per_tok": float(loss.mean())}
        print(name, res[name], flush=True)
    a1, z1, l1, off, ok1 = A["B_strict"]; a2, z2, l2, _, ok2 = A["P_float"]
    assert np.array_equal(a1, a2) and np.array_equal(z1, z2)
    ok = ok1 & ok2
    c = np.array(cls[off]) >> 4
    tab = {}
    for i, p in enumerate(PRIM):
        m = ok & (c == i)
        if m.sum() == 0:
            continue
        tab[p] = {"rows": int(m.sum()), "int4": float(l1[m].mean()), "bf16": float(l2[m].mean()),
                  "gap": float(l1[m].mean() - l2[m].mean()), "gap_bits_share": float((l1[m] - l2[m]).sum() / (l1[ok] - l2[ok]).sum())}
    res["by_class"] = tab
    print("| class | rows % | int4 bits/tok | bf16 | gap | gap rel % | share of total gap |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    n = ok.sum()
    for p, v in tab.items():
        print("| %s | %.2f | %.4f | %.4f | %+.4f | %.1f | %.1f %% |" % (p, 100 * v["rows"] / n, v["int4"], v["bf16"], v["gap"],
                                                                 100 * v["gap"] / v["bf16"], 100 * v["gap_bits_share"]))
    print("| all | 100 | %.4f | %.4f | %+.4f | | 100 %% |" % (l1[ok].mean(), l2[ok].mean(), l1[ok].mean() - l2[ok].mean()))
    # gap by the bf16 model's own surprise (where does rounding hurt)
    bins = [0, 0.1, 0.5, 1, 2, 4, 8, 100]
    print("\n| bf16 loss bin (bits) | rows % | gap bits/tok | share of gap |")
    print("|---|---:|---:|---:|")
    tot = (l1[ok] - l2[ok]).sum()
    res["by_bf16_loss"] = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ok & (l2 >= lo) & (l2 < hi)
        g = (l1[m] - l2[m])
        res["by_bf16_loss"].append([lo, hi, int(m.sum()), float(g.mean()) if m.sum() else 0, float(g.sum() / tot)])
        print("| %g-%g | %.1f | %+.4f | %.1f %% |" % (lo, hi, 100 * m.sum() / n, g.mean() if m.sum() else 0, 100 * g.sum() / tot))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
