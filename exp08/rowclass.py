#!/usr/bin/env python3
"""rowclass.py VOCAB_BITMAP (ROWS PBITS)... : transformer bits per class of the predicted byte (slot 08, family 8).
Classes of the target byte in the dictionary-coded stream (slot 03 section 4.1): code lead byte, code continuation
byte (2nd/3rd byte of a 1-3 byte code), space directly before a code, case mark (0x40 / 0x07), escape (0x0C) and the
escaped byte, other. A word-level unit (U1) removes the continuation rows; U4 also the case marks and spaces."""
import sys
import numpy as np

bm = np.unpackbits(np.fromfile(sys.argv[1], np.uint8), bitorder="little")
tok2byte = np.nonzero(bm)[0]
assert len(tok2byte) >= 208, len(tok2byte)
REC = np.dtype([("h", "u1", 8), ("p", "<u2", 208)])
names = ["code_lead", "code_cont", "space_before_code", "case_mark", "escape+escaped", "other"]
tot_bits = np.zeros(6); tot_rows = np.zeros(6); n_all = 0
for k in range(2, len(sys.argv), 2):
    rows = np.fromfile(sys.argv[k], REC)
    p = np.fromfile(sys.argv[k + 1], np.float32)
    tok = rows["h"][:, 0]; fl = rows["h"][:, 5]
    stream = (fl & 1) == 0
    b = tok2byte[np.minimum(tok, len(tok2byte) - 1)]
    # parse the byte sequence of stream rows into classes (position-wise, per row = class of that row's byte)
    sidx = np.nonzero(stream)[0]
    sb = b[sidx]
    cls = np.full(len(sb), 5, np.int8)
    i = 0
    n = len(sb)
    while i < n:
        x = sb[i]
        if x == 0x0C and i + 1 < n:
            cls[i] = 4; cls[i + 1] = 4; i += 2; continue
        if x in (0x40, 0x07):
            cls[i] = 3; i += 1; continue
        if x >= 0x80:
            L = 1
            if 0xD0 <= x:
                if i + 1 < n and 0x80 <= sb[i + 1] <= 0xCF:
                    L = 2
                elif x >= 0xF0 and i + 2 < n and sb[i + 1] >= 0xD0:
                    L = 3
            cls[i] = 0
            cls[i + 1:i + L] = 1
            if i > 0 and sb[i - 1] == 0x20 and cls[i - 1] == 5:
                cls[i - 1] = 2
            i += L; continue
        i += 1
    # row r predicts the byte of row r+1: class of the TARGET
    full = np.full(len(rows), -1, np.int8)
    full[sidx] = cls
    tgt = np.full(len(rows), -1, np.int8); tgt[:-1] = full[1:]
    ok = (p > 0) & (tgt >= 0)
    bits = -np.log2(np.maximum(p[ok], 1e-12))
    for c in range(6):
        m = tgt[ok] == c
        tot_bits[c] += bits[m].sum(); tot_rows[c] += m.sum()
    n_all += ok.sum()
    print("%s: scored rows %d, bits/row %.4f" % (sys.argv[k], ok.sum(), bits.mean()))
print("%-18s %8s %8s %9s %8s" % ("target class", "rows%", "bits%", "bits/row", "rows"))
for c in range(6):
    print("%-18s %8.2f %8.2f %9.4f %8d" % (names[c], 100 * tot_rows[c] / n_all, 100 * tot_bits[c] / tot_bits.sum(),
                                          tot_bits[c] / max(1, tot_rows[c]), tot_rows[c]))
print("all bits/row %.4f" % (tot_bits.sum() / n_all))
