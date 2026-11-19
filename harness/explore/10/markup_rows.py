#!/usr/bin/env python3
"""Slot 10, family 7 (separate prose and markup streams), first falsifier: how many transformer rows of the
leader's coder stream are wiki markup, by class.  Rows = stream bytes behind the two metadata blocks (the transformer
reads each such byte once; the 56 M inserted rows are not counted).  Structural bytes ([ ] { } | ! = < > newline)
stay literal in the stream; words inside markup are dictionary codes and are counted with their span.

Classes (a byte gets the first that applies):
  template   inside {{ ... }} (nesting tracked per page)
  table      lines that start with {| |} |- | or ! (whole line, incl. newline), outside templates
  linkline   lines made only of [[...]] links (categories, interwiki, lone images), outside templates
  tag        inside <...> or &lt;...&gt; on one line (refs, html, comments)
  prose      everything else

  python3 -I markup_rows.py censpruef_strom.bin out.tsv        (leader's stream: NOT usable, it remaps markup)
  python3 -I markup_rows.py enwik9 out.tsv raw                  (raw page text: upper bound on rows per class)
"""
import re, sys

RAW = len(sys.argv) > 3 and sys.argv[3] == 'raw'
GATE_END = 0 if RAW else 13_023_914
data = open(sys.argv[1], 'rb').read()
text = memoryview(data)[GATE_END:].tobytes()
if RAW:
    # raw enwik9: keep only page text (<text ...>...</text>), one page per anchor; XML escapes as in the dump
    parts = re.findall(rb'<text[^>]*>(.*?)</text>', text, re.S)
    text = b''.join(p + bytes.fromhex("20204c2fdf984e0a") for p in parts)
n = len(text)
cls = bytearray(n)          # 0 prose, 1 template, 2 table, 3 linkline, 4 tag
# templates: scan {{ and }} with depth, resetting at page anchors
ANCHOR = bytes.fromhex("20204c2fdf984e0a")
depth = 0; start = 0
tok = re.compile(rb'\{\{|\}\}|' + re.escape(ANCHOR))
for m in tok.finditer(text):
    t = m.group()
    if t == b'{{':
        if depth == 0: start = m.start()
        depth += 1
    elif t == b'}}':
        if depth > 0:
            depth -= 1
            if depth == 0:
                cls[start:m.end()] = b'\x01' * (m.end() - start)
    else:
        if depth > 0 and m.start() - start < 200_000:
            pass                      # unterminated template at page end: leave as prose (conservative)
        depth = 0
TABLE = re.compile(rb'^(?:\{\||\|\}|\|-|\||!)[^\n]*\n?', re.M)
for m in TABLE.finditer(text):
    s, e = m.span()
    if cls[s] == 0:
        seg = cls[s:e]
        cls[s:e] = bytes(2 if c == 0 else c for c in seg)
LINKLINE = re.compile(rb'^(?:\[\[[^\]\n]*\]\][ \t]*)+\n?', re.M)
for m in LINKLINE.finditer(text):
    s, e = m.span()
    if cls[s] == 0:
        cls[s:e] = bytes(3 if c == 0 else c for c in cls[s:e])
TAG = re.compile(rb'<[^<>\n]{0,400}>|&lt;.{0,400}?&gt;|&lt;!--.*?--&gt;', re.S)
for m in TAG.finditer(text):
    s, e = m.span()
    cls[s:e] = bytes(4 if c == 0 else c for c in cls[s:e])
names = ['prose', 'template', 'table', 'linkline', 'tag']
counts = [cls.count(i) for i in range(5)]
H_PER_ROW = 26.5 / (488_038_367 + 55_966_882)   # transformer hours per row (fed rows incl. inserted)
with open(sys.argv[2], 'w') as o:
    o.write('class\trows\tshare\ttransformer_h_upper\tKB_at_85\tKB_at_150\n')
    for nm, c in zip(names, counts):
        h = c * H_PER_ROW
        o.write(f'{nm}\t{c}\t{c / n:.4f}\t{h:.2f}\t{h * 85:.0f}\t{h * 150:.0f}\n')
    c = n - counts[0]; h = c * H_PER_ROW
    o.write(f'all_markup\t{c}\t{c / n:.4f}\t{h:.2f}\t{h * 85:.0f}\t{h * 150:.0f}\n')
print(open(sys.argv[2]).read())
# a few samples per class for eyeballing
for i in range(1, 5):
    p = cls.find(bytes([i]), n // 3)
    print(names[i], repr(text[p:p + 120]))
