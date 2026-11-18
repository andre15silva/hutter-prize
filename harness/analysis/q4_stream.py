#!/usr/bin/env python3
"""Q4 on the coder stream alone: word-level units and page/document lengths.

  python -I q4_stream.py <censpruef_strom.bin> <out dir>

(a) Units.  The dictionary transform (src/preprocess/dictionary.cpp of cmix-neif-2.0) writes a
word as a code of 1 to 3 bytes: [0x80-0xCF] | [0xD0-0xFF][0x80-0xCF] | [0xF0-0xFF][0xD0-0xFF][0x80-0xCF];
0x0C escapes one literal byte (every byte >= 0x80 of the text, e.g. each UTF-8 byte, and the
four control values); 0x40 marks a capitalised word, 0x07 an upper-case word, 0x06 ends
upper case.  Spaces and punctuation stay bytes.  Unit definitions, each a superset of the one
before:
  U1  dictionary code = 1 unit, every other byte = 1 unit            (the bound asked for)
  U2  + an escape pair (0x0C, literal) = 1 unit
  U3  + a case mark (0x40 / 0x07) joins the unit that follows it
  U4  + one space in front of a dictionary word joins that word       ("word with its space")
(b) Documents from page anchors (`  </page>\\n` after the transform = 20204c2fdf984e0a): the
transformer context restarts at every page except inside the leading run of redirect pages,
and a document is cut after 2^17 rows.  Here rows = stream bytes only; the exact version with
the inserted rows is q4_rows.py on the dump.
"""
import os
import sys

import numpy as np

ANCHOR = bytes.fromhex("20204c2fdf984e0a")
GATE_END = 13_023_914           # first stream byte behind the two metadata blocks (13,023,920 - 6-byte header)
ZONE_PAGES = [("redirect block", 71148), ("articles before the calendar block", 72079), ("calendar block", 3417),
              ("articles after the calendar block", 37522), ("census pages", 36519), ("image pages", 13908),
              ("Wikipedia: pages", 907), ("disambiguation pages", 7925)]
PIECE = 1 << 17
WIN = 2048


def find_all(b: np.ndarray, pat: bytes) -> np.ndarray:
    m = b[:len(b) - len(pat) + 1] == pat[0]
    for k in range(1, len(pat)):
        m &= b[k:len(b) - len(pat) + 1 + k] == pat[k]
    return np.flatnonzero(m)


def unit_masks(b: np.ndarray) -> dict:
    """boolean masks over the stream bytes"""
    n = b.size
    is_esc_byte = b == 0x0C
    # index of each byte within its run of 0x0C bytes: even index = escape char, odd = literal
    # 0x0C (runs are short, so the parity is built run position by run position)
    cur = is_esc_byte.copy()
    cur[1:] &= ~is_esc_byte[:-1]                      # run starts (index 0)
    esc_char = cur.copy()
    k = 0
    while True:
        nxt = np.zeros(n, dtype=bool)
        nxt[1:] = cur[:-1]
        nxt &= is_esc_byte
        if not nxt.any():
            break
        k += 1
        if k % 2 == 0:
            esc_char |= nxt
        cur = nxt
    literal = np.zeros(n, dtype=bool)
    literal[1:] = esc_char[:-1]                       # the byte behind an escape char is a literal
    free = ~literal & ~esc_char
    prefix = free & (b >= 0xD0)
    term = free & (b >= 0x80) & (b < 0xD0)
    case = free & ((b == 0x40) | (b == 0x07))
    # start of a dictionary code: a code byte whose predecessor is not a prefix byte
    prev_prefix = np.zeros(n, dtype=bool)
    prev_prefix[1:] = prefix[:-1]
    code_start = (prefix | term) & ~prev_prefix
    # a space that is followed by [case mark] + code start
    nxt_code = np.zeros(n, dtype=bool)
    nxt_code[:-1] = code_start[1:]
    nxt_case_code = np.zeros(n, dtype=bool)
    nxt_case_code[:-2] = case[1:-1] & code_start[2:]
    space_word = free & (b == 0x20) & (nxt_code | nxt_case_code)
    prev2_prefix = np.zeros(n, dtype=bool)
    prev2_prefix[2:] = prefix[:-2]
    return dict(esc=esc_char, literal=literal, prefix=prefix, term=term, case=case, space_word=space_word,
                code1=term & ~prev_prefix, code2=term & prev_prefix & ~prev2_prefix, code3=term & prev_prefix & prev2_prefix)


def main() -> None:
    path, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    b = np.fromfile(path, dtype=np.uint8)
    n = b.size
    print("stream %s: %s B, %d distinct byte values" % (path, f"{n:,}", np.unique(b).size))
    anchors = find_all(b, ANCHOR)
    print("page anchors: %d (last ends at %s, tail %s B)" % (anchors.size, f"{anchors[-1] + 8:,}", f"{n - anchors[-1] - 8:,}"))
    p0 = int(np.flatnonzero(b[GATE_END:anchors[0]] == 0x0B)[-1]) + GATE_END + 1      # page 0 starts behind the last slot end mark
    starts = np.concatenate(([p0], anchors[:-1] + 8))        # page start offsets, pages 0..N-1
    ends = anchors + 8                                       # page end (behind its anchor)
    npages = starts.size
    assert npages == sum(c for _, c in ZONE_PAGES), npages
    zones = [("metadata blocks (transformer off)", 0, GATE_END), ("text start (3 pseudo-articles)", GATE_END, p0)]
    k = 0
    for name, cnt in ZONE_PAGES:
        zones.append((name, int(starts[k]), int(ends[k + cnt - 1])))
        k += cnt
    zones.append(("tail", int(ends[-1]), n))
    M = unit_masks(b)

    def cnt(key, a, e):
        return int(np.count_nonzero(M[key][a:e]))

    rows = []
    for name, a, e in zones + [("all text zones (transformer on)", GATE_END, n), ("whole stream", 0, n)]:
        nb = e - a
        u1 = nb - cnt("prefix", a, e)
        u2 = u1 - cnt("esc", a, e)
        u3 = u2 - cnt("case", a, e)
        u4 = u3 - cnt("space_word", a, e)
        c1, c2, c3 = cnt("code1", a, e), cnt("code2", a, e), cnt("code3", a, e)
        rows.append((name, nb, u1, u2, u3, u4, c1, c2, c3, cnt("esc", a, e), cnt("case", a, e), cnt("space_word", a, e)))
    with open(os.path.join(out, "units_by_zone.tsv"), "w") as f:
        f.write("zone\tbytes\tU1\tU2\tU3\tU4\tcodes_1B\tcodes_2B\tcodes_3B\tescape_pairs\tcase_marks\tspace_before_word\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    print("\n### (a) units by zone\n")
    print("| zone | stream bytes | U1 units | rows saved U1 | U2 | U3 | U4 | 1-B codes | 2-B codes | 3-B codes | bytes in codes |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, nb, u1, u2, u3, u4, c1, c2, c3, es, ca, sw in rows:
        print("| %s | %s | %s | %.1f %% | %.1f %% | %.1f %% | %.1f %% | %s | %s | %s | %.1f %% |"
              % (name, f"{nb:,}", f"{u1:,}", 100 * (1 - u1 / nb), 100 * (1 - u2 / nb), 100 * (1 - u3 / nb), 100 * (1 - u4 / nb),
                 f"{c1:,}", f"{c2:,}", f"{c3:,}", 100 * (c1 + 2 * c2 + 3 * c3) / nb))
    name, nb, u1, u2, u3, u4, c1, c2, c3, es, ca, sw = rows[-2]
    codes = c1 + c2 + c3
    print("\nText zones: %s bytes; %s dictionary codes (%.1f %% 1 B, %.1f %% 2 B, %.1f %% 3 B; mean %.3f B) hold %.1f %% of the bytes; "
          "%s escape pairs (%.1f %% of bytes), %s case marks (%.1f %%), %s spaces directly in front of a dictionary word (%.1f %%); "
          "other single bytes %.1f %%."
          % (f"{nb:,}", f"{codes:,}", 100 * c1 / codes, 100 * c2 / codes, 100 * c3 / codes, (c1 + 2 * c2 + 3 * c3) / codes,
             100 * (c1 + 2 * c2 + 3 * c3) / nb, f"{es:,}", 200 * es / nb, f"{ca:,}", 100 * ca / nb, f"{sw:,}", 100 * sw / nb,
             100 * (nb - (c1 + 2 * c2 + 3 * c3) - 2 * es - ca - sw) / nb))
    print("bytes per U1 unit: 1 B %.2f %% of units, 2 B %.2f %%, 3 B %.2f %%; mean %.4f B/unit"
          % (100 * (u1 - c2 - c3) / u1, 100 * c2 / u1, 100 * c3 / u1, nb / u1))

    # ---- (b) documents, stream rows only
    nred = ZONE_PAGES[0][1]
    # the three text-start slots (sizes printed by the dump run: 490,360 / 1,685,370 / 82,445 B;
    # the few mark bytes between them are counted with the slot in front)
    doc_a = [GATE_END, GATE_END + 490_360, GATE_END + 490_360 + 1_685_370]
    doc_e = doc_a[1:] + [p0]
    # the redirect run and the page behind it are one document
    doc_a += [int(starts[0])] + [int(x) for x in starts[nred + 1:]]
    doc_e += [int(ends[nred])] + [int(x) for x in ends[nred + 1:]]
    L = np.array(doc_e, dtype=np.int64) - np.array(doc_a, dtype=np.int64)
    # pieces of at most 2^17 rows
    pieces = []
    for l in L:
        while l > PIECE:
            pieces.append(PIECE)
            l -= PIECE
        pieces.append(int(l))
    P = np.array(pieces, dtype=np.int64)
    tot = P.sum()
    print("\n### (b) documents by page anchors, rows = stream bytes only (no inserted rows)\n")
    print("%d documents (3 text-start slots, the redirect run with the page behind it, %d pages), %d pieces after the cut at 2^17 rows; %s bytes"
          % (L.size, L.size - 4, P.size, f"{tot:,}"))
    q = np.percentile(P, [10, 25, 50, 75, 90, 99])
    print("piece length in rows: mean %.0f, p10 %.0f, p25 %.0f, median %.0f, p75 %.0f, p90 %.0f, p99 %.0f, max %d"
          % (P.mean(), *q, P.max()))
    for t in (256, 1024, 2048, 4096):
        print("pieces with at most %d rows: %.1f %% of pieces, %.1f %% of bytes" % (t, 100 * (P <= t).mean(), 100 * P[P <= t].sum() / tot))
    prev = np.concatenate(([0], np.minimum(P[:-1], WIN)))
    print("\n| context rows in front of a byte | share of bytes, context restarts per document | share with the previous document's tail (<= 2048 rows) in front |")
    print("|---|---:|---:|")
    with open(os.path.join(out, "documents_stream_only.tsv"), "w") as f:
        f.write("threshold\tshare_reset\tshare_with_prev_tail\n")
        for t in (256, 1024, 2048):
            a = np.minimum(P, t).sum() / tot
            b2 = np.minimum(P, np.maximum(t - prev, 0)).sum() / tot
            print("| fewer than %d | %.2f %% | %.2f %% |" % (t, 100 * a, 100 * b2))
            f.write("%d\t%.6f\t%.6f\n" % (t, a, b2))
    # mean fill of the 2048-row window
    def fill(P, pre):
        s = 0.0
        for l, p in zip(P.tolist(), pre.tolist()):
            m = min(l, max(WIN - p, 0))           # rows whose context is still below the window
            s += m * p + m * (m - 1) / 2 + (l - m) * WIN
        return s / P.sum() / WIN
    print("mean fill of the 2048-row window: %.1f %% with a restart per document, %.1f %% with the previous tail in front"
          % (100 * fill(P, np.zeros_like(P)), 100 * fill(P, prev)))


if __name__ == "__main__":
    main()
