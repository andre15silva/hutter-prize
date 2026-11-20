"""Slot 19: multi-stream proxy order.  The first M ordered units of the leader's order are cut into B contiguous
chunks of equal bytes and re-emitted in byte lockstep (always the next unit of the chunk that has emitted the
fewest bytes so far), so every page keeps its in-chunk neighbours but is separated from them by ~B-1 pages of other
chunks, and early pages of late chunks are coded early -- the history a B-stream lockstep decoder would see, at page
granularity.

usage: interleave_order.py ORDER_LEADER ENWIK9 START M B OUT_IDS
"""
import re, sys

order_f, enwik, start, M, B, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
ids = [int(l.split()[1]) for l in open(order_f)][start:start + M]
want = set(ids)
size = {}
pg = re.compile(rb'<page>\s*<title>.*?</title>\s*<id>(\d+)</id>.*?</page>', re.S)
with open(enwik, 'rb') as f:
    data = f.read()
for m in pg.finditer(data):
    pid = int(m.group(1))
    if pid in want:
        size[pid] = m.end() - m.start()
del data
assert len(size) == len(ids), (len(size), len(ids))
# chunks of (nearly) equal bytes, cut at unit boundaries
tot = sum(size[p] for p in ids); chunks = [[] for _ in range(B)]; acc = 0
for p in ids:
    c = min(B - 1, int(acc * B / tot)); chunks[c].append(p); acc += size[p]
pos = [0] * B; done = [0] * B; order = []
while len(order) < M:
    c = min((done[k], k) for k in range(B) if pos[k] < len(chunks[k]))[1]
    pid = chunks[c][pos[c]]; pos[c] += 1; done[c] += size[pid]; order.append(pid)
assert sorted(order) == sorted(ids)
with open(out, 'w') as f:
    for pid in order:
        f.write(f'{pid}\n')
tot = sum(size.values())
print(f'M={M} B={B}: {tot:,} raw XML bytes, chunk sizes {[sum(size[p] for p in ch) for ch in chunks]}')
print('first 12 of new order (chunk index):', [next(k for k in range(B) if p in set(chunks[k])) for p in order[:12]])
print('wrote', out)
