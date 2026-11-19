#!/usr/bin/env python3
"""Slot 10: template rows the L1_TMPL_ABSTAIN build masks, counted on the coder stream up to each checkpoint.
Mirrors the automaton: after the metadata blocks, in page bodies (not the title line), depth counted on PP / RR
pairs; a token is masked when the depth is > 0 after the previous token.  Title lines (anchor .. first newline) are
excluded.  Output: pos, cumulative masked rows (for comparison with l1_progress.tsv positions).
  python3 -I tmpl_prefix.py censpruef_strom.bin STOP out.tsv
"""
import sys
ANCHOR = bytes.fromhex("20204c2fdf984e0a")
d = open(sys.argv[1], 'rb').read(int(sys.argv[2]))
GATE_END = 13_023_914 + 6
masked = 0; depth = 0; prev = -1; in_title = False
win = b''
out = open(sys.argv[3], 'w'); out.write('pos\tmasked_rows\n')
TICK = 50_107
for i in range(GATE_END, len(d)):
    b = d[i]
    # the zone for this byte was decided after the previous byte
    if depth > 0 and not in_title: masked += 1
    win = (win + bytes([b]))[-8:]
    if win == ANCHOR:
        in_title = True; depth = 0; prev = -1
    elif in_title:
        if b == 0x0a: in_title = False
    else:
        if b == 0x50 and prev == 0x50: depth += 1; prev = -1
        elif b == 0x52 and prev == 0x52:
            if depth > 0: depth -= 1
            prev = -1
        else: prev = b
    if (i + 1) % TICK == 0: out.write(f'{i + 1}\t{masked}\n')
out.write(f'{len(d)}\t{masked}\n')
print('masked rows', masked, 'of', len(d) - GATE_END)
