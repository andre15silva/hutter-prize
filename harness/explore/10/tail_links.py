#!/usr/bin/env python3
"""Slot 10, family 7: exact stream rows in each page's trailing link block (categories + interwiki + lone links
at the end of a page, i.e. the last run of lines of the form `[...]` before the page tail), in the leader's coder
stream.  The transformer context restarts behind the page, so gating these rows changes no later prose context.

  python3 -I tail_links.py censpruef_strom.bin out.tsv
"""
import re, sys
GATE_END = 13_023_914
ANCHOR = bytes.fromhex("20204c2fdf984e0a")
d = open(sys.argv[1], 'rb').read()
pos = GATE_END
pages = rows = esc = lines = interwiki = 0
iw_rows = 0
LINE = re.compile(rb'\[[^\n]*\]$')
IW = re.compile(rb'^\[[a-z\x80-\xff]{1,3}J')   # [xxJ... : interwiki form (language code may be a dictionary code)
while True:
    j = d.find(ANCHOR, pos)
    if j < 0: break
    page = d[pos:j]
    ls = page.split(b'\n')
    # skip the tail lines behind the body (comment/minor marker lines, start with a control byte or are empty)
    k = len(ls) - 1
    while k >= 0 and (ls[k] == b'' or ls[k][:1] < b' '):
        k -= 1
    n0 = k
    while k >= 0 and LINE.match(ls[k]):
        k -= 1
    blk = ls[k + 1:n0 + 1]
    if blk:
        pages += 1
        lines += len(blk)
        for l in blk:
            r = len(l) + 1
            rows += r; esc += l.count(b'\x0c')
            if IW.match(l): interwiki += 1; iw_rows += r
    pos = j + len(ANCHOR)
H = 26.5 / (488_038_367 + 55_966_882)
with open(sys.argv[2], 'w') as o:
    o.write('pages_with_block\tlines\trows\tescape_bytes\tinterwiki_lines\tinterwiki_rows\ttransformer_h\tKB_at_85\tKB_at_150\n')
    o.write(f'{pages}\t{lines}\t{rows}\t{esc}\t{interwiki}\t{iw_rows}\t{rows*H:.3f}\t{rows*H*85:.0f}\t{rows*H*150:.0f}\n')
print(open(sys.argv[2]).read())
