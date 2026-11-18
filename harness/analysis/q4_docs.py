#!/usr/bin/env python3
"""Q4(b): documents and attention context on the exact fed rows of the full stream.

  python -I q4_docs.py <baseline 2_package dir> <paket-zeilen.bin> <zonenmaske.u8> <censpruef_strom.bin> <out dir>
                       [--c40 <package dir of neif2-c40>]

Documents are built exactly as the package build does it (`mk_pkgdump.py` of
training/tf/2_package, imported read-only via its `dumpv2` module): document starts from flags
bit2 of the dump, header record and the first (pre-gate) row skipped (skip 1, shift 13,023,920 as
in the C40 package's `kennzahlen.json`), pieces cut at 2^17 fed rows, the closing token of each
document from the zone mask (`dokumentschluss`), scored rows = `zielspalten(...).bewerte`.  The
scored count must equal the published 487,298,491.

Then, per scored row, the context in front of it = fed rows of its own document before it
(including inserted prompt rows), optionally plus the last P rows of the previous document in
stream order (P = 512 / 1024 / 2048).  Reported overall and by zone of the document (zone of its
first stream row; the redirect run and the page behind it count as the redirect block).

Part 2 (word types, coder stream only): for each page behind the redirect block, the set of
dictionary-word types (dictionary codes; case marks are separate bytes, so case is folded); the
share of a page's types (= of its first-occurrence word tokens) that occur in the previous page,
in the last 512 / 1024 bytes of the previous page, in the page k before it (k = 2, 10, 100), and in
a uniformly random earlier page; for all types and for types with document frequency < 1 % of
pages.

With --c40: checks that the C40 package's doc-rows.int64 equals the same construction on its
zeilen.dump (i.e. that this is the package's document definition).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4_stream import ANCHOR, GATE_END, ZONE_PAGES, find_all, unit_masks  # noqa: E402

WIN = 2048
PIECE = 1 << 17
SHIFT = 13_023_920          # stream position of the first package token (= GATE_END + 6-byte header)
THRESH = (256, 512, 1024, 2048)
PREFIXES = (0, 512, 1024, 2048)


def doc_rows_of(dumpv2, f):
    starts, _ = dumpv2.dokumentstarts(f, 0, laut=False)
    n = len(f["src"])
    doc_rows = np.concatenate([starts, [n]]).astype(np.int64)
    L0 = np.diff(doc_rows)
    st = (L0 + PIECE - 1) // PIECE
    cuts = int((st - 1).sum())
    fort = np.zeros(len(doc_rows) - 1, dtype=bool)
    if cuts:
        neu = np.sort(np.concatenate([doc_rows[d] + np.arange(int(st[d]), dtype=np.int64) * PIECE
                                      for d in np.flatnonzero(st > 1)] + [doc_rows[:-1][st == 1]]))
        fort = ~np.isin(neu, doc_rows[:-1])
        doc_rows = np.concatenate([neu, [n]]).astype(np.int64)
    return doc_rows, cuts, fort


def zones_in_stream(b):
    anchors = find_all(b, ANCHOR)
    p0 = int(np.flatnonzero(b[GATE_END:anchors[0]] == 0x0B)[-1]) + GATE_END + 1
    starts = np.concatenate(([p0], anchors[:-1] + 8))
    ends = anchors + 8
    names = ["text start (3 pseudo-articles)"]
    bounds = [GATE_END]
    k = 0
    for name, cnt in ZONE_PAGES:
        names.append(name)
        bounds.append(int(starts[k]))
        k += cnt
    bounds.append(int(ends[-1]))
    names.append("tail")
    return names, np.array(bounds, dtype=np.int64), starts, ends


def part1(pkgdir, dump, gate, b, out, rep):
    sys.path.insert(0, pkgdir)
    import dumpv2  # noqa: E402  (upstream package code, read-only)
    daten, kopf, _ = dumpv2.lade(dump, skip=1)
    f = dumpv2.felder(daten, shift=SHIFT)
    for k in ("p1", "p2", "mb", "mc"):
        f.pop(k, None)
    n = len(f["src"])
    doc_rows, cuts, fort = doc_rows_of(dumpv2, f)
    nd = len(doc_rows) - 1
    kept = ~(np.fromfile(gate, dtype=np.uint8)[SHIFT:] > 0)
    ziel, _ = dumpv2.dokumentschluss(f, doc_rows, kept)
    weiter = np.zeros(nd, dtype=bool)
    weiter[:-1] = fort[1:]
    ziel = np.where(weiter, -1, ziel)
    _, _, scored, _ = dumpv2.zielspalten(f, doc_rows, 208, doc_ziel=ziel)
    del f["tok"]
    ns = int(scored.sum())
    src = f["src"]
    rep("fed rows %s, documents %s (cuts at 2^17 rows: %d), scored rows %s (published: 487,298,491), "
        "documents without closing token %d" % (f"{n:,}", f"{nd:,}", cuts, f"{ns:,}", int((ziel < 0).sum())))
    L = np.diff(doc_rows)
    ds = doc_rows[:-1]
    C = np.concatenate(([0], np.cumsum(scored, dtype=np.int64)))
    sc_doc = C[doc_rows[1:]] - C[ds]
    is_stream = src >= 0
    S = np.concatenate(([0], np.cumsum(is_stream, dtype=np.int64)))
    st_doc = S[doc_rows[1:]] - S[ds]
    # zone of a document = zone of its first stream row (stream coordinates = src + SHIFT - 6)
    names, bounds, _, _ = zones_in_stream(b)
    sidx = np.flatnonzero(is_stream)
    j = np.searchsorted(sidx, ds)
    first_src = np.where(j < sidx.size, src[sidx[np.minimum(j, sidx.size - 1)]].astype(np.int64), -1)
    pos_stream = first_src + SHIFT - 6
    zone = np.clip(np.searchsorted(bounds, pos_stream, side="right") - 1, 0, len(names) - 1)
    zone[first_src < 0] = 0
    # the merged redirect run + following page: the document that contains the first redirect page
    red = names.index("redirect block")
    zone[(pos_stream >= bounds[red]) & (pos_stream < bounds[red + 1])] = red
    nz = len(names)

    # ---- document lengths
    rep("\n#### Document lengths (fed rows: stream rows + inserted prompt rows; 2,048 = attention window)\n")
    q = np.percentile(L, [10, 25, 50, 75, 90, 99])
    rep("documents: %s; fed rows per document mean %.0f, p10 %.0f, p25 %.0f, median %.0f, p75 %.0f, p90 %.0f, p99 %.0f, max %d"
        % (f"{nd:,}", L.mean(), *q, L.max()))
    rep("stream rows per document: mean %.0f, median %.0f; inserted rows per document: mean %.0f, median %.0f"
        % (st_doc.mean(), np.median(st_doc), (L - st_doc).mean(), np.median(L - st_doc)))
    rep("\n| document length (fed rows) | documents | share of documents | share of fed rows | share of scored rows |")
    rep("|---|---:|---:|---:|---:|")
    edges = [0, 256, 512, 1024, 2048, 4096, 8192, 32768, 1 << 62]
    with open(os.path.join(out, "doc_lengths.tsv"), "w") as fo:
        fo.write("rows_from\trows_to\tdocs\tfed_rows\tscored_rows\n")
        for a, e in zip(edges[:-1], edges[1:]):
            m = (L > a) & (L <= e)
            lab = "%d - %d" % (a + 1, e) if e < 1 << 60 else "> %d" % a
            rep("| %s | %s | %.1f %% | %.1f %% | %.1f %% |" % (lab, f"{int(m.sum()):,}", 100 * m.mean(), 100 * L[m].sum() / n,
                                                          100 * sc_doc[m].sum() / ns))
            fo.write("%d\t%d\t%d\t%d\t%d\n" % (a + 1, min(e, int(L.max())), m.sum(), L[m].sum(), sc_doc[m].sum()))
    rep("\n| zone | documents | median fed rows | docs <= 2,048 rows | scored rows | share of all scored |")
    rep("|---|---:|---:|---:|---:|---:|")
    for z in range(nz):
        m = zone == z
        if not m.any():
            continue
        rep("| %s | %s | %.0f | %.1f %% | %s | %.1f %% |" % (names[z], f"{int(m.sum()):,}", np.median(L[m]), 100 * (L[m] <= WIN).mean(),
                                                         f"{int(sc_doc[m].sum()):,}", 100 * sc_doc[m].sum() / ns))

    # ---- context in front of scored rows
    prevL = np.concatenate(([0], L[:-1]))
    res = {}
    for P in PREFIXES:
        pre = np.minimum(prevL, P)
        for t in THRESH:
            k = np.minimum(L, np.maximum(t - pre, 0))
            cnt = C[ds + k] - C[ds]
            res[(P, t)] = np.bincount(zone, weights=cnt, minlength=nz)
    # mean fill of the window: sum over scored rows of min(pos + pre, W) / W, chunked
    fill = {P: np.zeros(nz) for P in PREFIXES}
    step = 1 << 25
    for a in range(0, n, step):
        e = min(n, a + step)
        sm = scored[a:e]
        idx = np.arange(a, e, dtype=np.int64)[sm]
        d = np.searchsorted(ds, idx, side="right") - 1
        p = idx - ds[d]
        for P in PREFIXES:
            fill[P] += np.bincount(zone[d], weights=np.minimum(p + np.minimum(prevL[d], P), WIN), minlength=nz)
    sz = np.bincount(zone, weights=sc_doc, minlength=nz)
    with open(os.path.join(out, "context_shares.tsv"), "w") as fo:
        fo.write("zone\tscored\tprefix\t" + "\t".join("ctx_lt_%d" % t for t in THRESH) + "\tmean_fill\n")
        for z in list(range(nz)) + [-1]:
            tot = sz.sum() if z < 0 else sz[z]
            if tot == 0:
                continue
            for P in PREFIXES:
                vals = [(res[(P, t)].sum() if z < 0 else res[(P, t)][z]) / tot for t in THRESH]
                fl = (fill[P].sum() if z < 0 else fill[P][z]) / tot / WIN
                fo.write("%s\t%d\t%d\t%s\t%.6f\n" % ("all" if z < 0 else names[z], tot, P, "\t".join("%.6f" % v for v in vals), fl))
    rep("\n#### Scored positions by context length in front of them (fed rows of the own document, + last P rows of the previous document)\n")
    rep("| prefix P | context < 256 | < 512 | < 1,024 | < 2,048 | mean window fill |")
    rep("|---|---:|---:|---:|---:|---:|")
    for P in PREFIXES:
        rep("| %s | %s | %.1f %% |" % ("none (as trained)" if P == 0 else "last %d rows" % P,
                                     " | ".join("%.2f %%" % (100 * res[(P, t)].sum() / ns) for t in THRESH),
                                     100 * fill[P].sum() / ns / WIN))
    rep("\nby zone (share of the zone's scored rows; P = 0 / 1,024):\n")
    rep("| zone | scored rows | < 256 | < 512 | < 1,024 | < 2,048 | fill | < 2,048 with P = 512 | with P = 1,024 | fill P = 1,024 |")
    rep("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for z in range(nz):
        if sz[z] == 0:
            continue
        rep("| %s | %s | %s | %.1f %% | %.1f %% | %.1f %% | %.1f %% |" % (
            names[z], f"{int(sz[z]):,}", " | ".join("%.1f %%" % (100 * res[(0, t)][z] / sz[z]) for t in THRESH),
            100 * fill[0][z] / sz[z] / WIN, 100 * res[(512, 2048)][z] / sz[z], 100 * res[(1024, 2048)][z] / sz[z],
            100 * fill[1024][z] / sz[z] / WIN))
    del scored, C, f


def check_c40(pkgdir, c40):
    sys.path.insert(0, pkgdir)
    import dumpv2  # noqa: E402
    daten, _, _ = dumpv2.lade(os.path.join(c40, "pkg", "zeilen.dump"))
    f = dumpv2.felder(daten)
    dr, cuts, _ = doc_rows_of(dumpv2, f)
    ref = np.fromfile(os.path.join(c40, "pkg", "doc-rows.int64"), dtype=np.int64)
    return "C40 check: doc-rows.int64 of the package (%d documents) %s the bit2 + 2^17 construction (%d documents, %d cuts)" % (
        len(ref) - 1, "EQUALS" if (len(ref) == len(dr) and (ref == dr).all()) else "DIFFERS FROM", len(dr) - 1, cuts)


def part2(b, out, rep):
    _, _, starts, ends = zones_in_stream(b)
    nred = ZONE_PAGES[0][1]
    M = unit_masks(b)
    term = M["term"]
    pos = np.flatnonzero(term)
    nb2 = M["code2"][pos] | M["code3"][pos]
    nb3 = M["code3"][pos]
    del M, term
    wid = b[pos].astype(np.int64)
    wid += np.where(nb2, b[np.maximum(pos - 1, 0)].astype(np.int64) << 8, 0)
    wid += np.where(nb3, b[np.maximum(pos - 2, 0)].astype(np.int64) << 16, 0)
    page = np.searchsorted(starts, pos, side="right") - 1
    keep = (page >= nred) & (pos < ends[np.maximum(page, 0)])
    pos, wid, page = pos[keep], wid[keep], page[keep]
    np_ = starts.size
    tail_off = ends[page] - pos                      # bytes from the token to the end of its page
    key = (page.astype(np.int64) << 24) | wid
    uk, first_idx = np.unique(key, return_index=True)
    upage = uk >> 24
    uwid = uk & 0xFFFFFF
    ntok_page = np.bincount(page, minlength=np_)
    ntypes_page = np.bincount(upage, minlength=np_)
    df = np.bincount(np.searchsorted(np.unique(uwid), uwid), minlength=np.unique(uwid).size)
    rare = df[np.searchsorted(np.unique(uwid), uwid)] < 0.01 * (np_ - nred)
    tails = {}
    for T in (512, 1024):
        tk = np.unique(key[tail_off <= T])
        tails[T] = tk
    rng = np.random.default_rng(1)
    pages = np.arange(nred + 1, np_)
    rnd = np.zeros(np_, dtype=np.int64)
    rnd[pages] = nred + (rng.random(pages.size) * (pages - nred)).astype(np.int64)
    ok = upage >= nred + 1
    tests = [("previous page", uk - (1 << 24), uk), ("last 1,024 B of the previous page", uk - (1 << 24), tails[1024]),
             ("last 512 B of the previous page", uk - (1 << 24), tails[512])]
    for k in (2, 10, 100):
        tests.append(("page %d before" % k, uk - (k << 24), uk))
    tests.append(("random earlier page (uniform over pages behind the redirect block)", (rnd[upage] << 24) | uwid, uk))
    tests.append(("last 1,024 B of a random earlier page", (rnd[upage] << 24) | uwid, tails[1024]))
    rep("\n#### Word types shared with other pages (pages behind the redirect block; dictionary codes only)\n")
    rep("%s pages, %s dictionary-word tokens, %s (page, type) pairs = first occurrences of a type in its page "
        "(%.1f %% of word tokens are first occurrences); %s distinct types; 'rare' = document frequency < 1 %% of pages "
        "(%.1f %% of first occurrences)" % (f"{np_ - nred:,}", f"{pos.size:,}", f"{uk.size:,}", 100 * uk.size / pos.size,
                                            f"{np.unique(uwid).size:,}", 100 * rare[ok].mean()))
    rep("\n| other context | share of a page's types found there, pooled | mean over pages | rare types, pooled |")
    rep("|---|---:|---:|---:|")
    with open(os.path.join(out, "type_overlap.tsv"), "w") as fo:
        fo.write("context\tpooled\tmean_over_pages\trare_pooled\n")
        for name, probe, ref in tests:
            hit = np.isin(probe[ok], ref)
            per_page = np.bincount(upage[ok], weights=hit, minlength=np_)
            m = ntypes_page[nred + 1:] > 0
            mean_pp = (per_page[nred + 1:][m] / ntypes_page[nred + 1:][m]).mean()
            r = hit[rare[ok]].mean()
            rep("| %s | %.1f %% | %.1f %% | %.1f %% |" % (name, 100 * hit.mean(), 100 * mean_pp, 100 * r))
            fo.write("%s\t%.6f\t%.6f\t%.6f\n" % (name, hit.mean(), mean_pp, r))


def main() -> None:
    pkgdir, dump, gate, stream, out = sys.argv[1:6]
    c40 = sys.argv[sys.argv.index("--c40") + 1] if "--c40" in sys.argv else None
    os.makedirs(out, exist_ok=True)
    lines = []

    def rep(s):
        print(s, flush=True)
        lines.append(s)
    if c40:
        rep(check_c40(pkgdir, c40))
    b = np.fromfile(stream, dtype=np.uint8)
    part1(pkgdir, dump, gate, b, out, rep)
    part2(b, out, rep)
    with open(os.path.join(out, "q4_docs_report.md"), "w") as fo:
        fo.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
