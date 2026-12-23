#!/usr/bin/env python3
"""Fixture for row_ce: fed rows of sampled documents of a training package, with the true PPMd
priors, side channels, targets and score flags, as the trainer's loader derives them.

  python -I row_fixture.py <upstream 2.0 root> <package dir> <priors dir> <out.bin>
                           [--docs 300] [--cap 8192] [--seed 1] [--prefix 0] [--min-rows 300]

The target / score / prior rules are upstream's (training/tf/2_package/dumpv2.py: zielspalten,
priorziel; imported, not copied): a row's target is the next stream row of its document, the
last row takes the document's closing token, a row is scored when it is not MASKED and has a
target, and its prior is the PPMd row of the target position (trimmed priors: row t-1 is the
distribution of token t) or the fixed prior0 row when flag bit4 is set.
Documents: whole documents behind the redirect run, drawn without replacement with probability
proportional to min(rows, cap); the first `cap` rows of each are written.
--prefix P: the last P fed rows of the preceding document (in stream order) are written in
front, unscored, with no context reset between them and the document (reset code 2 marks the
document's own first row).
Slot 107: --doclist FILE (one document id per line, written in that order, whole documents up to --cap rows).
Row layout (424 B): u8 tok, prev1, prev2, match_byte, match_class, target, score, reset; u16 prior[208].
"""
import os
import sys

import numpy as np

ROW = np.dtype([(n, "u1") for n in ("tok", "p1", "p2", "mb", "mc", "target", "score", "reset")] + [("prior", "<u2", (208,))])
MAGIC = b"HP03ROW1"


def main() -> None:
    up, pkg, pri, out = sys.argv[1:5]
    opt = dict(docs=300, cap=8192, seed=1, prefix=0, min_rows=300, range_lo=-1, range_hi=-1, doclist="")
    av = sys.argv[5:]
    while av:
        k = av.pop(0).lstrip("-").replace("-", "_")
        v = av.pop(0)
        opt[k] = v if k == "doclist" else int(v)
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(up, "training/tf/2_package"))
    import dumpv2
    data = np.memmap(os.path.join(pkg, "zeilen.dump"), dtype=dumpv2.SATZ, mode="r")
    f = dumpv2.felder(data)
    n = len(f["src"])
    doc_rows = np.fromfile(os.path.join(pkg, "doc-rows.int64"), dtype=np.int64)
    doc_ziel = np.fromfile(os.path.join(pkg, "doc-last-ziel.int32"), dtype=np.int32)
    strom_tok = np.fromfile(os.path.join(pkg, "ppmd-bytes.uint8"), dtype=np.uint8)
    assert doc_rows[0] == 0 and doc_rows[-1] == n and len(doc_ziel) == len(doc_rows) - 1, "package tables do not fit the dump"
    ziel, ziel_tok, bewerte, sent = dumpv2.zielspalten(f, doc_rows, 208, doc_ziel, strom_tok)
    pidx = dumpv2.priorziel(f, ziel)
    priors = np.memmap(os.path.join(pri, "ppmd-probs.float16"), dtype="<u2", mode="r").reshape(-1, 208)
    assert len(priors) == len(strom_tok), "priors and tokens differ in length"
    prior0 = np.fromfile(os.path.join(pkg, "z3-prior0.float16"), dtype="<u2")
    assert prior0.size == 208
    ok = bewerte & (ziel >= 0)
    assert np.array_equal(ziel_tok[ok], strom_tok[ziel[ok]]), "target tokens disagree with the token stream"
    print("package: %d rows, %d documents, %d tokens, %d scored rows" % (n, len(doc_rows) - 1, len(strom_tok), int(bewerte.sum())), flush=True)
    L = np.diff(doc_rows)
    redir_cum = np.concatenate(([0], np.cumsum(f["redir"], dtype=np.int64)))
    has_redir = (redir_cum[doc_rows[1:]] - redir_cum[doc_rows[:-1]]) > 0
    last_redir = int(np.flatnonzero(has_redir).max()) if has_redir.any() else 2
    cand = np.arange(len(L))
    cand = cand[(cand > max(last_redir, 2)) & (L[cand] >= opt["min_rows"])]
    w = np.minimum(L[cand], opt["cap"]).astype(np.float64)
    rng = np.random.default_rng(opt["seed"])
    pick = np.sort(rng.choice(cand, size=min(opt["docs"], cand.size), replace=False, p=w / w.sum()))
    if opt["range_lo"] >= 0:  # slot 62: an explicit document range, whole documents, no sampling
        pick = np.arange(opt["range_lo"], opt["range_hi"])
        print("range docs %d..%d first_row %d rows %d" % (opt["range_lo"], opt["range_hi"], doc_rows[opt["range_lo"]], doc_rows[opt["range_hi"]] - doc_rows[opt["range_lo"]]), flush=True)
    if opt["doclist"]:  # slot 107: an explicit document list
        pick = np.array([int(x) for x in open(opt["doclist"]).read().split()], dtype=np.int64)
        print("doclist %s: %d documents" % (opt["doclist"], len(pick)), flush=True)
    tot = sc = 0
    with open(out, "wb") as fo, open(out + ".docs.tsv", "w") as fd:
        fo.write(MAGIC)
        fd.write("doc\tfirst_row\trows_written\tprefix_rows\tscored\tfirst_src\n")
        for d in pick:
            lo = int(doc_rows[d])
            hi = int(min(doc_rows[d + 1], lo + opt["cap"]))
            pre = int(min(opt["prefix"], lo - doc_rows[d - 1])) if opt["prefix"] > 0 else 0
            a = lo - pre
            rows = np.zeros(hi - a, dtype=ROW)
            for name in ("tok", "p1", "p2", "mb", "mc"):
                rows[name] = f[name][a:hi]
            s = bewerte[a:hi].copy()
            s[:pre] = False
            rows["score"] = s
            rows["target"] = np.where(s, ziel_tok[a:hi], 0)
            rows["reset"][0] = 1
            if pre:
                rows["reset"][pre] = 2
            p = pidx[a:hi]
            rows["prior"] = prior0
            valid = p > 0
            rows["prior"][valid] = priors[p[valid] - 1]
            fo.write(rows.tobytes())
            tot += len(rows)
            sc += int(s.sum())
            src = f["src"][lo:hi]
            fd.write("%d\t%d\t%d\t%d\t%d\t%d\n" % (d, lo, hi - lo, pre, int(s.sum()), int(src[src >= 0][0]) if (src >= 0).any() else -1))
    print("%d documents (of %d behind the redirect run), %d rows, %d scored -> %s" % (len(pick), cand.size, tot, sc, out))


if __name__ == "__main__":
    main()
