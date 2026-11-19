#!/usr/bin/env python3
"""Slot 10, family 7: exact rows of templates and tables in the leader's coder stream (text zones), using its byte
remap ('{'->'P', '|'->'Q', '}'->'R'; preprocess/dictionary.cpp:181).  template = inside PP...RR (nesting, reset at
page anchors); table = lines starting with PQ ({|), QR (|}), Q (|, |-) or '!' outside templates.

  python3 -I stream_markup.py censpruef_strom.bin out.tsv
"""
import re, sys
GATE_END = 13_023_914
ANCHOR = bytes.fromhex("20204c2fdf984e0a")
t = open(sys.argv[1], 'rb').read()[GATE_END:]
n = len(t)
cls = bytearray(n)
depth = 0; start = 0
for m in re.finditer(rb'PP|RR|' + re.escape(ANCHOR), t):
    g = m.group()
    if g == b'PP':
        if depth == 0: start = m.start()
        depth += 1
    elif g == b'RR':
        if depth > 0:
            depth -= 1
            if depth == 0: cls[start:m.end()] = b'\x01' * (m.end() - start)
    else:
        depth = 0
tab = 0
for m in re.finditer(rb'^(?:PQ|QR|Q|!)[^\n]*\n?', t, re.M):
    s, e = m.span()
    if cls[s] == 0:
        k = cls[s:e].count(0); tab += k
        cls[s:e] = bytes(2 if c == 0 else c for c in cls[s:e])
tmpl = cls.count(1)
H = 26.5 / (488_038_367 + 55_966_882)
with open(sys.argv[2], 'w') as o:
    o.write('class\trows\tshare_of_text_rows\ttransformer_h\tKB_at_85\tKB_at_150\n')
    for nm, c in (('template', tmpl), ('table', tab), ('both', tmpl + tab)):
        o.write(f'{nm}\t{c}\t{c / n:.4f}\t{c * H:.3f}\t{c * H * 85:.0f}\t{c * H * 150:.0f}\n')
print(open(sys.argv[2]).read())
