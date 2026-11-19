"""Slot 09, family F7b: templated (bot-written) article families other than the US census pages.

For every non-redirect page, compute skeleton signatures and count clusters:
  sigA: first 160 chars of text with digits->0, [[links]]->L, Capitalised words->W, whitespace collapsed
  sigB: the sequence of section headings + names of the first 6 templates
Reports the largest clusters (pages, raw bytes) excluding pages that look like rambot census pages.
"""
import re, sys, collections

data = open(sys.argv[1], 'rb').read()
pg = re.compile(rb'<title>(.*?)</title>.*?<text xml:space="preserve">(.*?)</text>', re.S)
link = re.compile(rb'\[\[[^\]]*\]\]'); cap = re.compile(rb"[A-Z][\w'\-]*"); dig = re.compile(rb'\d+')
ws = re.compile(rb'\s+'); head = re.compile(rb'^(=+)\s*(.*?)\s*\1\s*$', re.M); tpl = re.compile(rb'\{\{\s*([^|}\n]*)')
A = collections.defaultdict(lambda: [0, 0, []]); B = collections.defaultdict(lambda: [0, 0, []])
census = 0; n = 0; tot = 0
for m in pg.finditer(data):
    title, text = m.groups()
    if text[:9].upper() == b'#REDIRECT' or len(text) < 200:
        continue
    n += 1; tot += len(text)
    if b'As of the [[census]]' in text or b'As of the census of 2000' in text:
        census += 1; continue
    s = text[:160]
    s = link.sub(b'L', s); s = dig.sub(b'0', s); s = cap.sub(b'W', s); s = ws.sub(b' ', s)
    a = A[s]; a[0] += 1; a[1] += len(text)
    if len(a[2]) < 3: a[2].append(title)
    hs = b'|'.join(h[1].lower() for h in head.findall(text)[:12])
    ts = b'|'.join(t.strip().lower() for t in tpl.findall(text)[:6])
    key = hs + b'#' + ts
    if hs:
        b = B[key]; b[0] += 1; b[1] += len(text)
        if len(b[2]) < 3: b[2].append(title)
print(f'non-redirect pages >=200 B: {n}, {tot/1e6:.1f} MB; census-like skipped: {census}')
for name, D in (('sigA (opening skeleton)', A), ('sigB (headings+templates)', B)):
    print('\n==', name)
    big = sorted(D.items(), key=lambda kv: -kv[1][1])[:40]
    for k, (c, by, ex) in big:
        if c < 50: continue
        print(f'{c:7d} pages {by/1e6:7.2f} MB  {k[:110]!r}  e.g. {ex}')
    for thr in (100, 300, 1000):
        cs = [v for v in D.values() if v[0] >= thr]
        print(f'clusters >= {thr} pages: {len(cs)}, pages {sum(v[0] for v in cs)}, {sum(v[1] for v in cs)/1e6:.1f} MB')
