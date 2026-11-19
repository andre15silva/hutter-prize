#!/usr/bin/env python3
"""Slot 11: where the leader's coded bits go, by kind of decoded line.

  python -I line_costs.py <dictionary> <coder_stream> <l1_dump.bin> <start_pos> <out.tsv>

Decodes the word-coded coder stream (Dictionary::Decode of cmix-neif-2.0, case flags applied) from
start_pos, assigns every stream byte to the decoded line it produces, classifies lines by their
decoded text, and sums the exact final cost and the transformer-alone cost of slot 09's L1 dump
(24-B records: u32 pos, u8 byte, u8 flags, u8 mb, u8 ml, f32 final, tf, fxcm, ppmd).
The other reversible transforms of the entry (aliases, computed values, ...) are not undone, so
line texts are approximate; the costs are exact per stream byte.
"""
import re
import sys

import numpy as np


def perm_table():
    p = []
    for c in range(256):
        if ord('{') <= c < 127:
            c += ord('P') - ord('{')
        elif ord('P') <= c < ord('T'):
            c -= ord('P') - ord('{')
        elif ord(':') <= c <= ord('?') or ord('J') <= c <= ord('O'):
            c ^= 0x70
        if c in (ord('X'), ord('`')):
            c ^= ord('X') ^ ord('`')
        p.append(c)
    return p


def code_index(b):
    b1 = b[0]
    if b1 < 0xD0:
        return b1 - 0x80
    if len(b) == 2:
        return 80 + (b1 - 0xD0) * 80 + (b[1] - 0x80)
    b2, b3 = b[1], b[2]
    if b2 >= 0xF0:
        return 44880 + (b1 - 0xF0) * 1280 + (b2 - 0xF0) * 80 + (b3 - 0x80)
    return 3920 + ((b1 - 0xF0) * 32 + (b2 - 0xD0)) * 80 + (b3 - 0x80)


KINDS = [
    ("interwiki", re.compile(r"^\[\[[a-z][a-z\-]{1,11}:[^\]]*\]\]\s*$")),
    ("category", re.compile(r"^\[\[category:", re.I)),
    ("image_line", re.compile(r"^\[\[(image|file):", re.I)),
    ("heading", re.compile(r"^=+.*=+\s*$")),
    ("table", re.compile(r"^(\{\||\|-|\|\}|!)")),
    ("template_param", re.compile(r"^\s*\|")),
    ("template_open", re.compile(r"^\s*(\{\{|\}\})")),
    ("list", re.compile(r"^[*#:;]")),
    ("xml_meta", re.compile(r"^\s*(<|&lt;)")),
    ("blank", re.compile(r"^\s*$")),
]


def kind_of(line):
    for k, rx in KINDS:
        if rx.search(line):
            if k in ("list",) and "http" in line:
                return "list_url"
            return k
    if "http://" in line:
        return "prose_url"
    return "prose"


def main():
    dic, strom, dump, start, out = sys.argv[1:6]
    start = int(start)
    words = re.findall(rb"[a-z]+", open(dic, "rb").read())
    perm = perm_table()
    rec = np.dtype([("pos", "<u4"), ("b", "u1"), ("fl", "u1"), ("mb", "u1"), ("ml", "u1"),
                    ("fin", "<f4"), ("tf", "<f4"), ("fx", "<f4"), ("pp", "<f4")])
    d = np.memmap(dump, rec, "r")
    i0 = int(np.searchsorted(d["pos"], start))
    d = d[i0:]
    pos = np.asarray(d["pos"], dtype=np.int64)
    assert np.all(np.diff(pos) == 1), "dump positions are not contiguous"
    s = np.memmap(strom, np.uint8, "r")
    raw = bytes(s[pos[0]:pos[-1] + 1])
    assert raw == bytes(d["b"]), "dump bytes differ from the stream"
    n = len(raw)
    line_of = np.zeros(n, dtype=np.int64)
    lines = []
    cur = []
    upper = cap = esc = False
    pend = []
    for i in range(n):
        c = perm[raw[i]]
        emitted = b""
        if pend:
            pend.append(c)
            if len(pend) == 2 and c > 0xCF:
                pass
            else:
                w = code_index(pend)
                pend = []
                wd = words[w] if 0 <= w < len(words) else b""
                if cap and wd:
                    wd = wd[:1].upper() + wd[1:]
                    cap = False
                if upper:
                    wd = wd.upper()
                emitted = wd
        elif esc:
            esc = False
            upper = False
            emitted = bytes([c])
        elif c == 0x0C:
            esc = True
        elif c == 0x07:
            upper = True
        elif c == 0x40:
            cap = True
        elif c == 0x06:
            upper = False
        elif c >= 0x80:
            if c > 0xCF:
                pend = [c]
            else:
                wd = words[c - 0x80] if c - 0x80 < len(words) else b""
                if cap and wd:
                    wd = wd[:1].upper() + wd[1:]
                    cap = False
                if upper:
                    wd = wd.upper()
                emitted = wd
        else:
            if not (97 <= c <= 122 or 65 <= c <= 90):
                upper = False
            if (cap or upper) and 97 <= c <= 122:
                c = c - 32
            cap = False
            emitted = bytes([c])
        line_of[i] = len(lines)
        for ch in emitted:
            if ch == 10:
                lines.append(bytes(cur).decode("latin-1"))
                cur = []
            else:
                cur.append(ch)
    lines.append(bytes(cur).decode("latin-1"))
    kinds = np.array([kind_of(l) for l in lines])
    k_of_byte = kinds[line_of]
    fin = np.asarray(d["fin"], dtype=np.float64)
    tf = np.asarray(d["tf"], dtype=np.float64)
    T = fin.sum()
    with open(out, "w") as fo:
        fo.write("kind\tstream_bytes\tshare_bytes\tfinal_bits\tshare_final\tfinal_bpb\ttf_bpb\tlines\n")
        for k in sorted(set(kinds.tolist()), key=lambda k: -fin[k_of_byte == k].sum()):
            sel = k_of_byte == k
            fo.write("%s\t%d\t%.4f\t%.0f\t%.4f\t%.4f\t%.4f\t%d\n" % (k, sel.sum(), sel.mean(), fin[sel].sum(),
                     fin[sel].sum() / T, fin[sel].mean(), tf[sel].mean(), int((kinds == k).sum())))
    print(open(out).read())
    with open(out + ".sample.txt", "w", encoding="latin-1") as fs:
        for k in sorted(set(kinds.tolist())):
            idx = np.flatnonzero(kinds == k)[:15]
            fs.write("== %s\n" % k)
            for j in idx:
                fs.write(lines[j][:160] + "\n")


if __name__ == "__main__":
    main()
