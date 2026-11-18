#!/usr/bin/env python3
"""Q4 on the fed rows of the transformer (the dump run of training/tf/1_dump, record format of
its README section 4): exact document lengths in rows, empty-window shares, and word-level
units over everything the transformer is fed (stream rows and inserted rows).

  python -I q4_rows.py <paket-zeilen.bin> <censpruef_strom.bin> <out dir>

Records (12 B): int32 src (-1 = inserted) | uint8 tok prev1 prev2 match_b match_cls flags | uint16.
flags: bit0 inserted, bit1 MASKED, bit2 document start, bit3 redirect page, bit4 prior0 row
(no stream target), bit5 reinjected alias/contributor byte, bit6 contributor byte, bit7
metadata prompt row.
"""
import os
import sys

import numpy as np

WIN = 2048
REC = np.dtype([("src", "<i4"), ("tok", "u1"), ("prev1", "u1"), ("prev2", "u1"), ("match_b", "u1"), ("match_cls", "u1"),
                ("flags", "u1"), ("res", "<u2")])


def main() -> None:
    dump, stream, out = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    raw = np.memmap(dump, dtype=REC, mode="r")
    # paket-zeilen.bin of the dump run starts with a header record (src = -2); zeilen.dump of a
    # training package is the same table without it
    rec = raw[1:] if raw[0]["src"] == -2 else raw
    n = rec.shape[0]
    flags = np.ascontiguousarray(rec["flags"])
    tok = np.ascontiguousarray(rec["tok"])
    src = np.ascontiguousarray(rec["src"])
    ins = (flags & 1) != 0
    masked = (flags & 2) != 0
    dstart = (flags & 4) != 0
    is_stream = src >= 0
    print("fed rows %s: stream rows %s, inserted %s (flag) / %s (src < 0); MASKED %s; document starts %s; redirect-page rows %s; prior0 rows %s; "
          "reinjected %s; contributor %s; metadata prompt rows %s"
          % (f"{n:,}", f"{int(is_stream.sum()):,}", f"{int(ins.sum()):,}", f"{int((~is_stream).sum()):,}", f"{int(masked.sum()):,}",
             f"{int(dstart.sum()):,}", f"{int(((flags & 8) != 0).sum()):,}", f"{int(((flags & 16) != 0).sum()):,}",
             f"{int(((flags & 32) != 0).sum()):,}", f"{int(((flags & 64) != 0).sum()):,}", f"{int(((flags & 128) != 0).sum()):,}"))
    # A fed row is scored when its prediction is used for a stream byte: not MASKED and not a
    # prior0 row (flag bit4 = no stream target).  This is upstream's rule (dumpv2.zielspalten)
    # up to the last row of each document, whose target is not in the dump.
    scored = ~masked & ((flags & 16) == 0)
    ns = int(scored.sum())
    print("scored rows (not MASKED, with a stream target): %s; of them stream rows %s, inserted rows %s"
          % (f"{ns:,}", f"{int((scored & is_stream).sum()):,}", f"{int((scored & ~is_stream).sum()):,}"))

    # ---- documents
    ds = np.flatnonzero(dstart)
    if ds.size == 0 or ds[0] != 0:
        ds = np.concatenate(([0], ds))
    L = np.diff(np.concatenate((ds, [n])))
    C = np.concatenate(([0], np.cumsum(scored, dtype=np.int64)))
    I = np.concatenate(([0], np.cumsum(~is_stream, dtype=np.int64)))
    sc_doc = C[ds + L] - C[ds]
    ins_doc = I[ds + L] - I[ds]
    # rows in front of the first stream row of a document (the prompt)
    first_stream = np.searchsorted(np.flatnonzero(is_stream), ds)
    fs_idx = np.flatnonzero(is_stream)
    lead = np.where(first_stream < fs_idx.size, fs_idx[np.minimum(first_stream, fs_idx.size - 1)] - ds, L)
    lead = np.minimum(lead, L)
    print("\n### documents (context restarts): %s; rows per document mean %.0f, median %.0f, p10 %.0f, p25 %.0f, p75 %.0f, p90 %.0f, p99 %.0f, max %d"
          % (f"{ds.size:,}", L.mean(), *np.percentile(L, [50, 10, 25, 75, 90, 99]), L.max()))
    print("inserted rows per document: mean %.1f, median %.0f, p90 %.0f; rows in front of the first stream row: mean %.1f, median %.0f, p90 %.0f"
          % (ins_doc.mean(), np.median(ins_doc), np.percentile(ins_doc, 90), lead.mean(), np.median(lead), np.percentile(lead, 90)))
    print("\n| document length (fed rows) | documents | share of documents | share of fed rows | share of scored rows |")
    print("|---|---:|---:|---:|---:|")
    edges = [0, 256, 1024, 2048, 4096, 8192, 32768, 1 << 62]
    with open(os.path.join(out, "doc_length_hist.tsv"), "w") as f:
        f.write("rows_from\trows_to\tdocs\tfed_rows\tscored_rows\n")
        for a, b in zip(edges[:-1], edges[1:]):
            m = (L > a) & (L <= b)
            lab = "%d - %d" % (a + 1, b) if b < 1 << 60 else "> %d" % a
            print("| %s | %s | %.1f %% | %.1f %% | %.1f %% |" % (lab, f"{int(m.sum()):,}", 100 * m.mean(), 100 * L[m].sum() / n, 100 * sc_doc[m].sum() / ns))
            f.write("%d\t%d\t%d\t%d\t%d\n" % (a + 1, min(b, int(L.max())), m.sum(), L[m].sum(), sc_doc[m].sum()))
    prev = np.concatenate(([0], np.minimum(L[:-1], WIN)))
    print("\n| rows of context in front of a scored row | scored rows, restart per document | with the previous document's last <= 2048 rows in front |")
    print("|---|---:|---:|")
    with open(os.path.join(out, "empty_window.tsv"), "w") as f:
        f.write("threshold\tshare_reset\tshare_with_prev_tail\n")
        for t in (64, 256, 1024, 2048):
            a = (C[ds + np.minimum(L, t)] - C[ds]).sum() / ns
            t2 = np.maximum(t - prev, 0)
            b = (C[ds + np.minimum(L, t2)] - C[ds]).sum() / ns
            print("| fewer than %d | %.2f %% | %.2f %% |" % (t, 100 * a, 100 * b))
            f.write("%d\t%.6f\t%.6f\n" % (t, a, b))
    # mean window fill over scored rows: sum over scored rows of min(position, 2048) / 2048
    pos_sum = 0.0
    step = 1 << 24
    for a in range(0, n, step):
        b = min(n, a + step)
        idx = np.arange(a, b, dtype=np.int64)
        d = np.searchsorted(ds, idx, side="right") - 1
        p = np.minimum(idx - ds[d], WIN)
        pos_sum += float(p[scored[a:b]].sum())
    print("mean fill of the 2048-row window at scored rows: %.1f %%" % (100 * pos_sum / ns / WIN))

    # ---- word-level units over the fed rows
    vals = np.unique(np.fromfile(stream, dtype=np.uint8))
    assert vals.size == 208
    t2b = np.zeros(256, dtype=np.uint8)
    t2b[:208] = vals
    other = tok >= 208                       # sentinel / mark tokens: one unit each
    b = t2b[tok]
    b[other] = 0x01
    is_esc = b == 0x0C
    cur = is_esc.copy()
    cur[1:] &= ~is_esc[:-1]
    esc_char = cur.copy()
    k = 0
    while True:
        nxt = np.zeros(n, dtype=bool)
        nxt[1:] = cur[:-1]
        nxt &= is_esc
        if not nxt.any():
            break
        k += 1
        if k % 2 == 0:
            esc_char |= nxt
        cur = nxt
    literal = np.zeros(n, dtype=bool)
    literal[1:] = esc_char[:-1]
    free = ~literal & ~esc_char
    prefix = free & (b >= 0xD0)
    term = free & (b >= 0x80) & (b < 0xD0)
    case = free & ((b == 0x40) | (b == 0x07))
    prev_prefix = np.zeros(n, dtype=bool)
    prev_prefix[1:] = prefix[:-1]
    code_start = (prefix | term) & ~prev_prefix
    nxt_code = np.zeros(n, dtype=bool)
    nxt_code[:-1] = code_start[1:]
    nxt_case_code = np.zeros(n, dtype=bool)
    nxt_case_code[:-2] = case[1:-1] & code_start[2:]
    space_word = free & (b == 0x20) & (nxt_code | nxt_case_code)
    print("\n### word-level units over the fed rows\n")
    print("| rows | count | U1: dictionary code = 1 unit | U2: + escape pairs | U3: + case marks | U4: + space in front of a word |")
    print("|---|---:|---:|---:|---:|---:|")
    with open(os.path.join(out, "units_fed_rows.tsv"), "w") as f:
        f.write("rows\tcount\tU1\tU2\tU3\tU4\n")
        for name, m in (("all fed rows", np.ones(n, dtype=bool)), ("stream rows", is_stream), ("inserted rows", ~is_stream)):
            c = int(m.sum())
            u1 = c - int((prefix & m).sum())
            u2 = u1 - int((esc_char & m).sum())
            u3 = u2 - int((case & m).sum())
            u4 = u3 - int((space_word & m).sum())
            print("| %s | %s | %s (-%.1f %%) | %s (-%.1f %%) | %s (-%.1f %%) | %s (-%.1f %%) |"
                  % (name, f"{c:,}", f"{u1:,}", 100 * (1 - u1 / c), f"{u2:,}", 100 * (1 - u2 / c), f"{u3:,}", 100 * (1 - u3 / c),
                     f"{u4:,}", 100 * (1 - u4 / c)))
            f.write("%s\t%d\t%d\t%d\t%d\t%d\n" % (name, c, u1, u2, u3, u4))


if __name__ == "__main__":
    main()
