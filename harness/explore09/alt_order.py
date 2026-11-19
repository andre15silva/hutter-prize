"""Slot 09, F6: an alternative, compressor-computable order for the first M ordered units of the leader's order.

usage: alt_order.py ORDER_OUT_FILE ENWIK9 START M OUT_IDS [method]
  ORDER_OUT_FILE  "index id" lines written by a -DL1_SHUF build with L1_ORDER_OUT
  START           index of the first ordered unit (71148), M units are reordered
  method          greedy (default): nearest-neighbour chain on TF-IDF cosine from the leader's first page
                  window: next page = most similar to the mean of the last 8 chosen pages
Features per page: lower-cased word tokens (>= 3 letters) of the text, wikilink targets (x2) and categories (x3),
idf-weighted, l2-normalised; features in 2..M/5 documents, the 40,000 most frequent kept.
"""
import re, sys, math, collections
import numpy as np
import torch

order_f, enwik, start, M, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
method = sys.argv[6] if len(sys.argv) > 6 else 'greedy'
ids = [int(l.split()[1]) for l in open(order_f)][start:start + M]
want = set(ids)
data = open(enwik, 'rb').read()
pg = re.compile(rb'<page>\s*<title>(.*?)</title>\s*<id>(\d+)</id>.*?<text xml:space="preserve">(.*?)</text>', re.S)
text = {}
for m in pg.finditer(data):
    pid = int(m.group(2))
    if pid in want:
        text[pid] = (m.group(1), m.group(3))
del data
assert len(text) == len(ids), (len(text), len(ids))
tok = re.compile(rb'[a-z]{3,}'); lnk = re.compile(rb'\[\[([^\]|#]+)'); cat = re.compile(rb'\[\[category:([^\]|]+)', re.I)
docs = []
for pid in ids:
    t, x = text[pid]
    c = collections.Counter(tok.findall(x.lower()))
    for l in lnk.findall(x):
        c[b'L:' + l.strip().lower()] += 2
    for l in cat.findall(x):
        c[b'C:' + l.strip().lower()] += 3
    for w in tok.findall(t.lower()):
        c[b'T:' + w] += 3
    docs.append(c)
df = collections.Counter()
for c in docs:
    df.update(c.keys())
keep = [f for f, n in df.items() if 2 <= n <= M // 5]
keep.sort(key=lambda f: -df[f]); keep = keep[:40000]
fi = {f: i for i, f in enumerate(keep)}
X = torch.zeros(M, len(keep))
for r, c in enumerate(docs):
    for f, n in c.items():
        j = fi.get(f)
        if j is not None:
            X[r, j] = (1 + math.log(n)) * math.log(M / df[f])
X = X / X.norm(dim=1, keepdim=True).clamp_min(1e-9)
S = X @ X.T
S.fill_diagonal_(-1)
print(f'{M} pages, {len(keep)} features; mean nn similarity {S.max(1).values.mean():.3f}')


def chain_score(order):
    o = torch.tensor(order)
    return S[o[:-1], o[1:]].mean().item()


leader = list(range(M))
print(f'leader order: mean consecutive similarity {chain_score(leader):.4f}')
used = torch.zeros(M, dtype=torch.bool); cur = 0; used[0] = True; order = [0]
last = [0]
for _ in range(M - 1):
    if method == 'window':
        v = S[last].mean(0)
    else:
        v = S[cur].clone()
    v[used] = -9
    nxt = int(v.argmax()); order.append(nxt); used[nxt] = True; cur = nxt
    last = (last + [nxt])[-8:]
print(f'{method} order: mean consecutive similarity {chain_score(order):.4f}')
# how far pages move: mean |new index - leader index|
mv = np.abs(np.arange(M) - np.argsort(order)).mean()
print(f'mean displacement vs leader order: {mv:.0f} positions')
with open(out, 'w') as f:
    for i in order:
        f.write(f'{ids[i]}\n')
print('wrote', out)
