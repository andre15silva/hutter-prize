"""Slot 97: compare the coder output of two L1 runs checkpoint by checkpoint (l1_progress.tsv: pos, out_bytes, ...).
usage: cmp_progress.py <reference l1_progress.tsv> <candidate l1_progress.tsv>"""
import sys


def load(p):
    d = {}
    for line in open(p):
        if line.startswith('#'):
            continue
        f = line.split('\t')
        if len(f) > 5 and f[5] == 'c':
            d[int(f[0])] = int(f[1])
    return d


a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
same = [p for p in common if a[p] == b[p]]
diff = [p for p in common if a[p] != b[p]]
print(f'common checkpoints {len(common)} (last pos {common[-1]:,}); identical out_bytes {len(same)}; different {len(diff)}')
if diff:
    p = diff[0]
    print(f'first difference at pos {p:,}: ref {a[p]:,} cand {b[p]:,}')
last = common[-1]
print(f'at pos {last:,}: ref {a[last]:,} cand {b[last]:,} delta {b[last] - a[last]:+,} B')
for frac in (0.25, 0.5, 0.75):
    p = common[int(frac * (len(common) - 1))]
    print(f'  at pos {p:,}: delta {b[p] - a[p]:+,} B')
