"""Slot 09: code length of the enwik9 page metadata under a dedicated typed model.

Fields per page: page id, revision id, timestamp, contributor (user id+name or ip), minor flag.
Every cost is an adaptive (sequential, decodable) code length in bits; no field is
charged with knowledge of the future. Names are charged once at first use with an
order-2 adaptive char model (so we can compare against the leader's block + contributor
article). Output: a table of bits per field.
"""
import math, re, sys, collections, bisect, datetime

PATH = sys.argv[1]
data = open(PATH, 'rb').read()
pg = re.compile(rb'<page>\s*<title>(.*?)</title>\s*<id>(\d+)</id>\s*<revision>\s*<id>(\d+)</id>\s*'
                rb'<timestamp>(.*?)</timestamp>\s*<contributor>\s*(.*?)</contributor>\s*(<minor />)?', re.S)
pages = []
for m in pg.finditer(data):
    title, pid, rid, ts, contrib, minor = m.groups()
    t = datetime.datetime.strptime(ts.decode(), '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc)
    u = re.search(rb'<username>(.*?)</username>\s*<id>(\d+)</id>', contrib)
    if u:
        c = ('u', int(u.group(2)), u.group(1))
    else:
        ip = re.search(rb'<ip>(.*?)</ip>', contrib)
        c = ('i', 0, ip.group(1) if ip else b'')
    pages.append((int(pid), int(rid), int(t.timestamp()), c, minor is not None))
N = len(pages)
print('pages', N, 'all pages', data.count(b'<page>'))
del data


class Adaptive:
    """Adaptive frequency model over symbols with escape (KT-like, +0.5)."""
    def __init__(self):
        self.c = collections.Counter(); self.n = 0
    def cost(self, s, nsym):
        k = self.c.get(s, 0)
        bits = -math.log2((k + 0.5) / (self.n + 0.5 * nsym))
        self.c[s] += 1; self.n += 1
        return bits


def log_bin(v):
    """Encode a non-negative int as (bucket=bit length, low bits uniform)."""
    b = v.bit_length()
    return b, max(b - 1, 0)


class IntCoder:
    """Adaptive bucket (bit length) + sign under a context, raw low bits.
    Raw low bits are an upper bound; a real coder models the top bit or two of them."""
    def __init__(self):
        self.m = collections.defaultdict(Adaptive)
    def cost(self, v, ctx=0, signed=False):
        bits = 0.0
        if signed:
            s = 0 if v == 0 else (1 if v > 0 else 2)
            bits += self.m[('s', ctx)].cost(s, 3); v = abs(v)
            if v == 0: return bits
        b, raw = log_bin(v)
        bits += self.m[ctx].cost(b, 40) + raw
        return bits


costs = collections.Counter()

# 1. page id deltas in page order (the file is sorted by page id)
ic = IntCoder(); prev = 0
for p in pages:
    costs['pageid'] += ic.cost(p[0] - prev - 1, 0); prev = p[0]

# 2. revision ids, conditioned on the contributor (coded first, section 4) and the previous page.
#    Candidates: (a) old-era interpolation residual, (b) delta to the last revid of the same contributor,
#    (c) delta to the previous page's revid, (d) window code. A 4-way adaptive selector picks the
#    cheapest candidate (two-part code: selector cost is charged), which is decodable.
EDGE = 17_000_000
ics = {k: IntCoder() for k in 'abc'}; win = Adaptive(); sel = collections.defaultdict(Adaptive)
last_old = None; last_by = {}; prev_rid = None
for p in pages:
    pid, rid, c = p[0], p[1], p[3]
    key = (c[0], c[2])
    cand = {}
    f = 15898943 if last_old is None else last_old[1] + (pid - last_old[0])
    cand['a'] = ('a', rid - f)
    if key in last_by: cand['b'] = ('b', rid - last_by[key])
    if prev_rid is not None: cand['c'] = ('c', rid - prev_rid)
    # price each candidate without updating, then update only the chosen one
    def price(k, v):
        ic = ics[k]; b = v
        s_ = 0 if b == 0 else (1 if b > 0 else 2)
        m = ic.m[('s', 0)]; bits = -math.log2((m.c.get(s_, 0) + 0.5) / (m.n + 1.5))
        if b != 0:
            bl, raw = log_bin(abs(b)); m2 = ic.m[0]
            bits += -math.log2((m2.c.get(bl, 0) + 0.5) / (m2.n + 20)) + raw
        return bits
    opts = {k: price(k, v) for k, (_, v) in cand.items()}
    if rid >= EDGE:
        w = (rid - EDGE) >> 12
        opts['d'] = -math.log2((win.c.get(w, 0) + 0.5) / (win.n + 0.5 * ((45_000_000 - EDGE) >> 12))) + 12
    ctxs = ('u' if c[0] == 'u' else 'i', key in last_by)
    best = min(opts, key=lambda k: opts[k] - math.log2((sel[ctxs].c.get(k, 0) + 0.5) / (sel[ctxs].n + 2)))
    costs['rev_sel'] += sel[ctxs].cost(best, 4)
    if best == 'd':
        costs['rev_val'] += win.cost((rid - EDGE) >> 12, (45_000_000 - EDGE) >> 12) + 12
    else:
        costs['rev_val'] += ics[best].cost(cand[best][1], 0, signed=True)
        if rid >= EDGE: win.c[(rid - EDGE) >> 12] += 1; win.n += 1
    if rid < EDGE: last_old = (pid, rid)
    last_by[key] = rid; prev_rid = rid
print('revid selector use', {k: sum(v.c[k] for v in sel.values()) for k in 'abcd'})

# 3. timestamps, coded after all revids (decoder knows the full revid set), in revid-sorted order.
#    Forecast: previous timestamp + gap * local rate, rate = median-free robust slope over last K records.
#    Several K tried; the best K is reported separately (picking it costs ~2 bits total).
order = sorted(range(N), key=lambda i: pages[i][1])
R = [pages[i][1] for i in order]; T = [pages[i][2] for i in order]
best_ts = None
for K in (1, 4, 9, 32):
    ic_ts = IntCoder(); tot_ts = 0.0
    for j in range(N):
        if j == 0: f = T[0]; ctx = 40
        else:
            j0 = max(0, j - K)
            dr = R[j - 1] - R[j0]; dt = T[j - 1] - T[j0]
            rate = dt / dr if dr > 0 else 0.0
            g = R[j] - R[j - 1]
            f = T[j - 1] + int(round(g * rate)); ctx = min(g.bit_length(), 39)
        tot_ts += ic_ts.cost(T[j] - f, ctx, signed=True)
    print('timestamp K', K, f'{tot_ts/8:,.0f} B')
    if best_ts is None or tot_ts < best_ts: best_ts = tot_ts
costs['timestamp'] = best_ts

# 4. contributor: kind (user/ip), then index among seen contributors (adaptive frequency with
#    escape), new ones pay their name with an adaptive order-2 char model + id as raw-ish int.
kind = Adaptive(); who = Adaptive(); chars = collections.defaultdict(Adaptive); ic_uid = IntCoder()
seen_c = set()
for p in pages:
    c = p[3]
    costs['contrib_kind'] += kind.cost(c[0], 2)
    key = (c[0], c[2])
    if key in seen_c:
        costs['contrib_seen'] += who.cost(key, len(seen_c) + 1)
    else:
        costs['contrib_seen'] += who.cost('NEW', len(seen_c) + 1)
        h = b'\0\0'
        for ch in c[2] + b'\n':
            costs['contrib_names'] += chars[h].cost(ch, 256); h = h[1:] + bytes([ch])
        if c[0] == 'u':
            costs['contrib_uid'] += ic_uid.cost(c[1], 0)
        seen_c.add(key)
        who.c[key] += 1; who.n += 1

# 5. minor flag, context = contributor kind
mn = collections.defaultdict(Adaptive)
for p in pages:
    costs['minor'] += mn[p[3][0]].cost(p[4], 2)

tot = sum(costs.values())
for k, v in costs.items():
    print(f'{k:14s} {v/8:12,.0f} B  {v/N:7.2f} bits/page')
print(f'{"TOTAL":14s} {tot/8:12,.0f} B  {tot/N:7.2f} bits/page')
print('without names', f'{(tot - costs["contrib_names"])/8:,.0f} B')
print('old-era pages', sum(p[1] < EDGE for p in pages), 'users', len(seen_c))
