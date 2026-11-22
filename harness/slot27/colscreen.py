#!/usr/bin/env python3
"""Slot 27 (item 3, reversible transforms -> wiki-table transposition): how much column information inside wiki tables
does the leader's coder leave unused?  Exact screen on slot 09's L1 dump (final coder cost per stream byte).

For every byte inside a table block (stream 'PQ' ... 'QR', i.e. '{|' ... '|}' after the leader's symbol remap) we
build a "copy from the cell above" predictor: the byte at the same offset of the same column in the previous table
row (and the row before that).  Its prediction is mixed with the leader's coder probability of the actual byte,
p_mix = w*p_col + (1-w)*p_coder, with w adapted online (causal) per context bucket.  The mixture is a valid
distribution, so sum(-log2 p_mix) - sum(fin) is an exact achievable change of the coded size for this region (before
the cost of running the model).  Table transposition can only make this same column information local; if the
copy-above mixture finds ~0, the transform has nothing to work with.

  python -I colscreen.py <l1_dump.bin> [gate_offset]
"""
import math
import sys

import numpy as np

DT = np.dtype([('pos', '<u4'), ('b', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'), ('fin', '<f4'), ('tf', '<f4'),
               ('fx', '<f4'), ('pp', '<f4')])
Q, MINUS, NL = ord('Q'), ord('-'), 10


def main():
    d = np.memmap(sys.argv[1], dtype=DT, mode='r')
    G = int(sys.argv[2]) if len(sys.argv) > 2 else 18_930_000
    b = np.asarray(d['b'][G:])
    fin = np.asarray(d['fin'][G:], dtype=np.float64)
    tot = fin.sum()
    s = bytes(b)
    blocks = []
    i = 0
    while True:
        a = s.find(b'PQ', i)
        if a < 0:
            break
        e = s.find(b'QR', a)
        if e < 0:
            break
        blocks.append((a, e + 2))
        i = e + 2
    # adaptive mixing state per bucket: bucket = (has_above, above_matches_so_far(0..3), offset bucket)
    W = {}
    lr = 0.02
    base = gain_bits = 0.0
    n_bytes = n_pred = n_hit = 0
    stats = {}
    for a, e in blocks:
        prev_row, prev2_row = {}, {}   # column index -> bytes of that cell
        cur_row = {}
        col, cell = -1, bytearray()
        line_start = True
        line_start_prev = True
        run = 0
        for p in range(a, e):
            x = b[p]
            pc = 2.0 ** (-fin[p])
            # context: position inside the current cell of the current row
            above = prev_row.get(col)
            above2 = prev2_row.get(col)
            j = len(cell)
            pred = above[j] if (above is not None and j < len(above)) else None
            pred2 = above2[j] if (above2 is not None and j < len(above2)) else None
            if pred is not None:
                key = (min(run, 3), min(j, 7), pred2 == pred)
                w = W.get(key, 0.05)
                pcol = 0.9 if x == pred else 0.1 / 207
                pm = w * pcol + (1 - w) * pc
                # online gradient step on -log pm wrt w (clipped to [0.001, 0.999])
                g = -(pcol - pc) / pm
                W[key] = min(0.999, max(0.001, w - lr * g * w * (1 - w)))
                bits = -math.log2(pm)
                n_pred += 1
                n_hit += x == pred
                st = stats.setdefault(key, [0, 0.0, 0.0])
                st[0] += 1
                st[1] += fin[p]
                st[2] += bits
                run = run + 1 if x == pred else 0
            else:
                bits = fin[p]
            base += fin[p]
            gain_bits += bits
            n_bytes += 1
            # update the row/cell structure AFTER coding x (causal)
            if line_start and x == Q:
                # a new cell line (or a row separator 'Q-')
                if col >= 0:
                    cur_row[col] = bytes(cell)
                col += 1
                cell = bytearray()
                run = 0
            elif x == MINUS and p > a and b[p - 1] == Q and line_start_prev:
                # 'Q-' at line start = new table row
                prev2_row, prev_row = prev_row, dict(cur_row)
                cur_row, col, cell = {}, -1, bytearray()
            elif x == Q and p > a and b[p - 1] == Q:
                # inline cell separator 'QQ' ('||')
                if col >= 0:
                    cur_row[col] = bytes(cell[:-1])
                col += 1
                cell = bytearray()
                run = 0
            elif x != NL:
                cell.append(x)
            line_start_prev = line_start
            line_start = x == NL
    print(f"region {len(b):,} bytes, {tot / 8e3:.1f} KB coded; tables {len(blocks)}, {n_bytes:,} bytes, "
          f"{base / 8e3:.1f} KB ({base / tot * 100:.2f} % of bits)")
    print(f"bytes with a cell above: {n_pred:,} ({n_pred / max(1, n_bytes) * 100:.1f} %), copy-above hit rate "
          f"{n_hit / max(1, n_pred) * 100:.1f} %")
    print(f"mixture: {gain_bits / 8e3:.2f} KB vs leader {base / 8e3:.2f} KB: change {(gain_bits - base) / 8e3:+.2f} KB "
          f"({(gain_bits - base) / tot * 100:+.3f} % of the region's bits)")
    for k in sorted(stats, key=lambda k: -stats[k][0])[:12]:
        n, f0, f1 = stats[k]
        print("  bucket run=%d off=%d agree2=%d: n %8d leader %.3f bpc -> mix %.3f bpc (%+.2f KB)"
              % (k[0], k[1], k[2], n, f0 / n, f1 / n, (f1 - f0) / 8e3))


if __name__ == "__main__":
    main()
