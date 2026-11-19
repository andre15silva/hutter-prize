#!/usr/bin/env python3
"""Slot 10: coded-byte delta of the L1_TMPL_ABSTAIN run vs slot 02's exact control, per checkpoint, against the
masked template rows up to that point (tmpl_prefix.py; file offsets are coder positions - 6).
  python3 abst_compare.py VARIANT/l1_progress.tsv CONTROL/l1_progress.tsv tmpl_prefix.tsv
"""
import sys
def load(p):
    r = {}
    for line in open(p):
        f = line.split('\t')
        if f[0].isdigit(): r[int(f[0])] = int(f[1])
    return r
v, c = load(sys.argv[1]), load(sys.argv[2])
m = {}
for line in open(sys.argv[3]):
    f = line.split('\t')
    if f[0].isdigit(): m[int(f[0])] = int(f[1])
mk = sorted(m)
def masked_at(pos):
    off = pos - 6; best = 0
    for k in mk:
        if k <= off: best = m[k]
        else: break
    return best
common = sorted(set(v) & set(c))
first = next((p for p in common if v[p] != c[p]), None)
print('checkpoints in common', len(common), 'first differing pos', first)
print('pos\tctl_bytes\tvar_bytes\tdelta_B\tmasked_rows\tbits_per_masked_row')
step = max(1, len(common) // 25)
for p in common[::step] + common[-1:]:
    d = v[p] - c[p]; n = masked_at(p)
    print(f'{p}\t{c[p]}\t{v[p]}\t{d:+d}\t{n}\t{(8 * d / n) if n else float("nan"):.4f}')
