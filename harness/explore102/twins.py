#!/usr/bin/env python3
"""Slot 102: calendar day<->year twins (J008 deletion / J006 expert), exact counts and window-priced costs.

usage: twins.py ENWIK9 STREAM_FULL STREAM_RATE_TSV OUTDIR ORDER
  ORDER: runs/e09/order_leader.txt ('rank page_id'); stream page k = rank k (checked on plain-text titles)

* Raw side (enwik9): calendar pages by KalKey group (order_codec.h). Year pages (group 0) and day pages (group 4)
  are split into sections (E events, B births, D deaths, O other). List entries are parsed.
  - day<->year: day line "* [[Y]] - rest" on page "Month D" vs year line "* [[Month D]] - rest" on page "Y"
    (also "* [[Month D]]" + "** rest" sub-bullets). Classes: exact (day line == year line with the date link
    replaced by the year link), rest (same rest, different separator/spacing), norm (same after normalising
    b./born, d./died, ndash, whitespace, trailing dot), link (same first non-date link), none.
  - b./d. year<->year: deaths line on Y2 "* [[Dd]] - rest (b. [[B]])" vs births line on B
    "* [[Db]] - rest (d. [[Y2]])": exact if the rests agree with the (d./b.) note swapped.
* Stream side: pages split at the page anchor; title = first line. Raw list lines ("*"-initial) are mapped to the
  stream page's "*"-initial lines in order when the counts agree.
* Prices: the leader's exact per-window cost (0.1 % windows). (a) uniform window rate; (b) the window's cost on its
  list-line bytes only (upper bound for list lines).
"""
import sys, os, re, json, math, collections
import numpy as np

ENW, STREAM, RATE, OUT, ORDER = sys.argv[1:6]
SEP = b'  L/\xdf\x98N\n'
MONTHS = 'January February March April May June July August September October November December'.split()


def isd(s):
    return len(s) > 0 and all('0' <= c <= '9' for c in s)


def kalkey(t):
    """(group, value) as in order_codec.h KalKey, or None."""
    for mo, m in enumerate(MONTHS):
        if t.startswith(m):
            if t == m:
                return (5, mo)
            r = t[len(m):]
            if not r.startswith(' ') or not isd(r[1:]) or len(r) - 1 > 6:
                return None
            v = int(r[1:])
            if len(r) - 1 <= 2:
                return (4, (mo + 1) * 32 + v)
            if len(r) - 1 == 4:
                return (6, v * 16 + mo)
            return None
    if len(t) > 10 and (t.startswith('Deaths in ') or t.startswith('Births in ')):
        r = t[10:]
        return (7, 2 * int(r) + (t[0] == 'B')) if (len(t) <= 14 and isd(r)) else None
    bc = t.endswith(' BC') and len(t) > 3
    m = t[:-3] if bc else t
    i = 0
    while i < len(m) and '0' <= m[i] <= '9':
        i += 1
    if i == 0 or i > 6:
        return None
    v = int(m[:i]); sv = -2 * v - 1 if bc else 2 * v
    if i == len(m):
        return (0, sv) if i <= 4 else None
    if i + 1 == len(m) and m[i] == 's' and m[i - 1] == '0':
        return (1, sv)
    suf = m[i:]
    if suf[:2] in ('st', 'nd', 'rd', 'th'):
        if suf[2:] == ' century':
            return (2, sv)
        if suf[2:] == ' millennium':
            return (3, sv)
    return None


def yearval(s):
    s = s.strip()
    m = re.fullmatch(r'(\d{1,4})( BC)?', s)
    if not m:
        return None
    v = int(m.group(1))
    return -v if m.group(2) else v


unesc = lambda s: s.replace('&lt;', '<').replace('&gt;', '>').replace('&quot;', '"').replace('&amp;', '&')

# ---------------------------------------------------------------- raw pages
data = open(ENW, 'rb').read()
pg = re.compile(rb'<title>(.*?)</title>\s*<id>(\d+)</id>.*?<text[^>]*?(?:/>|>(.*?)</text>)', re.S)
raw = {}; id2t = {}
for m in pg.finditer(data):
    t = m.group(1).decode('utf-8', 'replace')
    k = kalkey(unesc(t))
    if k is None:
        continue
    raw[unesc(t)] = (k, (m.group(3) or b'').decode('utf-8', 'replace'))
    id2t[int(m.group(2))] = unesc(t)
del data
print('raw calendar pages', len(raw), collections.Counter(k[0] for k, _ in raw.values()), file=sys.stderr, flush=True)

# ---------------------------------------------------------------- stream pages
sb = open(STREAM, 'rb').read()
seps = []
i = sb.find(SEP)
while i >= 0:
    seps.append(i)
    i = sb.find(SEP, i + 1)
seps.append(len(sb))
spage = {}           # title -> (start of SEP, end)
grp_bytes = collections.Counter(); grp_pages = collections.Counter(); grp_span = {}
order = {}
for line in open(ORDER):
    r, q = line.split(); order[int(r)] = int(q)
tchk = collections.Counter()
for kk, (a, b) in enumerate(zip(seps[:-1], seps[1:])):
    s = a + len(SEP)
    e = sb.find(b'\n', s, b)
    if e < 0:
        continue
    st = sb[s:e].decode('utf-8', 'replace')
    t = id2t.get(order.get(kk + 1, -1))   # segment k (after the k-th anchor) is rank k+1; rank 0 precedes the first anchor
    if kalkey(st) is not None:
        tchk['plain_title_agrees' if st == t else 'plain_title_disagrees'] += 1
        if st != t and tchk['plain_title_disagrees'] < 5:
            print('title mismatch', kk, a, repr(st), repr(t), file=sys.stderr)
    if t is None:
        continue
    k = kalkey(t)
    spage[t] = (a, b, e + 1)
    grp_bytes[k[0]] += b - a; grp_pages[k[0]] += 1
    lo, hi = grp_span.get(k[0], (1 << 62, 0)); grp_span[k[0]] = (min(lo, a), max(hi, b))
print('stream pages', len(seps) - 1, 'calendar', len(spage), 'spans', grp_span, dict(tchk), file=sys.stderr, flush=True)

# ---------------------------------------------------------------- window prices
rows = [l.split('\t') for l in open(RATE) if l[:1].isdigit()]
wf = np.array([int(r[0]) for r in rows], dtype=np.int64)
wt = np.array([int(r[1]) for r in rows], dtype=np.int64)
wo = np.array([float(r[2]) for r in rows]) * 8.0     # bits per window
wrate = wo / (wt - wf)
cum = np.concatenate([[0.0], np.cumsum(wo)])


def C(pos):   # cumulative bits up to stream offset pos, uniform within windows
    w = np.searchsorted(wf, pos, side='right') - 1
    return cum[w] + (pos - wf[w]) * wrate[w]


def cost_a(s, e):
    return C(e) - C(s)


# list-only rate: in windows overlapping the calendar block, the window cost over the '*' line bytes
cal_lo = min(v[0] for v in grp_span.values()); cal_hi = max(v[1] for v in grp_span.values())
w0 = int(np.searchsorted(wf, cal_lo, side='right') - 1); w1 = int(np.searchsorted(wf, cal_hi, side='left'))
listb = np.zeros(len(wf))
pos = int(wf[w0])
end = int(wt[w1 - 1])
seg = sb[pos:end]
off = 0
for ln in seg.split(b'\n'):
    n = len(ln) + 1
    if ln[:1] == b'*':
        a = pos + off; b = a + n
        while a < b:
            w = int(np.searchsorted(wf, a, side='right') - 1)
            c = min(b, int(wt[w]))
            listb[w] += c - a
            a = c
    off += n
lrate = np.where(listb > 0, wo / np.maximum(listb, 1), 0.0)


def cost_b(s, e):
    t = 0.0
    while s < e:
        w = int(np.searchsorted(wf, s, side='right') - 1)
        c = min(e, int(wt[w]))
        t += (c - s) * lrate[w]
        s = c
    return t


# ---------------------------------------------------------------- parse sections and entries
head_re = re.compile(r'^(=+)\s*(.*?)\s*\1\s*$')
date_link = r'\[\[((?:%s) \d{1,2})(?:\|[^\]]*)?\]\]' % '|'.join(MONTHS)
year_link = r'\[\[(\d{1,4}(?: BC)?)(?:\|[^\]]*)?\]\]'
sepr = r'\s*(?:-|&ndash;|–|&mdash;|—|:|,)?\s*'
y_entry = re.compile(r'^\*\s*' + date_link + r'(' + sepr + r')(.*)$')
d_entry = re.compile(r'^\*\s*' + year_link + r'(' + sepr + r')(.*)$')
link_re = re.compile(r'\[\[([^\]\|#]+)(?:#[^\]\|]*)?(?:\|[^\]]*)?\]\]')
date_t = re.compile(r'^(%s) \d{1,2}$' % '|'.join(MONTHS))


def sec_class(h, prev):
    l = h.lower()
    if 'birth' in l: return 'B'
    if 'death' in l: return 'D'
    if 'event' in l: return 'E'
    return None


def sections(text):
    """yield (line_no, line, section_class) for every line; list-line ordinal kept by caller."""
    cls = 'O'; top = 'O'
    for no, line in enumerate(text.split('\n')):
        m = head_re.match(line)
        if m:
            lev = len(m.group(1)); c = sec_class(m.group(2), cls)
            if lev <= 2:
                top = c or 'O'; cls = top
            else:
                cls = c or top
            continue
        yield no, line, cls


def first_link(s):
    for m in link_re.finditer(s):
        n = m.group(1).strip()
        if date_t.match(n) or yearval(n) is not None:
            continue
        return n[:1].upper() + n[1:]
    return None


def norm(s):
    s = s.replace('&ndash;', '-').replace('–', '-').replace('&mdash;', '-').replace('—', '-')
    s = re.sub(r'\((?:b\.|born)\s*', '(b. ', s); s = re.sub(r'\((?:d\.|died)\s*', '(d. ', s)
    s = re.sub(r'\s+', ' ', s).strip().rstrip('.').strip()
    return s


# per calendar page: list lines with their ordinal among '*' lines
pages = {}
for t, (k, x) in raw.items():
    if k[0] not in (0, 4):
        continue
    L = []
    ordn = 0
    pend_date = None
    for no, line, cls in sections(x):
        if line[:1] == '*':
            L.append((ordn, line, cls))
            ordn += 1
    pages[t] = (k, L, ordn)

# stream line spans for each page (list lines only), aligned by ordinal
span = {}
align = collections.Counter()
for t, (k, L, nlist) in pages.items():
    if t not in spage:
        align['no_stream_page'] += 1; continue
    a, b, body = spage[t]
    sl = []
    p = body
    while p < b:
        q = sb.find(b'\n', p, b)
        q = b if q < 0 else q + 1
        if sb[p:p + 1] == b'*':
            sl.append((p, q))
        p = q
    if len(sl) != nlist:
        align['count_mismatch'] += 1; continue
    align['ok'] += 1
    span[t] = sl
print('alignment', dict(align), file=sys.stderr, flush=True)

# year index: (date, section) -> list of year-page entries
yidx = collections.defaultdict(list)     # (D, S) -> [(yearval, idx, rest, line, title, ord)]
ycount = 0
births = collections.defaultdict(list)   # (B year, name) -> entries
for t, (k, L, _) in pages.items():
    if k[0] != 0:
        continue
    Y = t; yv = yearval(Y)
    if yv is None:
        continue
    cur_date = None
    for ordn, line, cls in L:
        m = y_entry.match(line)
        if m:
            D, sep, rest = m.group(1), m.group(2), m.group(3)
            if rest.strip() == '':
                cur_date = D; continue
            cur_date = None
            yidx[(D, cls)].append((yv, ycount, rest, line, Y, ordn, D, sep)); ycount += 1
            if cls == 'B':
                births[(yv, first_link(rest))].append((rest, line, D, ordn))
        elif line.startswith('**') and cur_date:
            rest = line.lstrip('*').strip()
            yidx[(cur_date, cls)].append((yv, ycount, rest, line, Y, ordn, cur_date, None)); ycount += 1
        else:
            cur_date = None
for v in yidx.values():
    v.sort()
print('year entries', ycount, file=sys.stderr, flush=True)

# ---------------------------------------------------------------- day pages: classify, rank-0, deletion set
cls_cnt = collections.Counter(); cls_cost = collections.defaultdict(lambda: [0, 0, 0.0, 0.0])
deltas = collections.Counter()
rank0 = collections.Counter()
examples = collections.defaultdict(list)
dele = []          # (title, ordn, stream bytes, cost_a, cost_b)
DELCLS = tuple(os.environ.get('DELCLS', 'exact,rest').split(','))
LINES = []         # every day-page list line: (title, ordn, class, deleted, start, end)
flags = collections.Counter()
order_viol = 0
day_lines = 0


def pos_of(t, ordn):
    return span[t][ordn] if t in span else None


for t, (k, L, _) in pages.items():
    if k[0] != 4:
        continue
    D = t
    secs = collections.defaultdict(list)
    for ordn, line, cls in L:
        secs[cls].append((ordn, line))
    for S, lines in secs.items():
        cands = yidx.get((D, S), [])
        used = set()
        yprev = None
        entries = []
        for ordn, line in lines:
            day_lines += 1
            m = d_entry.match(line)
            if not m or S == 'O':
                c = 'unparsed' if S != 'O' else 'other_section'
                cls_cnt[c] += 1
                entries.append((ordn, line, None, None, c, None))
                continue
            Y, sep, rest = m.group(1), m.group(2), m.group(3)
            yv = yearval(Y)
            if yprev is not None:
                deltas[yv - yprev] += 1
            # classify against same (D, Y, S) candidates
            same = [c for c in cands if c[0] == yv and c[1] not in used]
            best = 'none'; bc = None
            fl = first_link(rest); nr = norm(rest)
            for c in same:
                exact_line = c[3] is not None and c[7] is not None and \
                    re.sub(date_link, '[[' + Y + ']]', c[3], count=1) == line
                if exact_line:
                    best, bc = 'exact', c; break
            if best == 'none':
                for lvl, test in (('rest', lambda c: c[2] == rest), ('norm', lambda c: norm(c[2]) == nr),
                                  ('link', lambda c: fl is not None and first_link(c[2]) == fl)):
                    hit = [c for c in same if test(c)]
                    if hit:
                        best, bc = lvl, hit[0]; break
            # rank-0 for J006: first unused candidate with year >= yprev
            avail = [c for c in cands if c[1] not in used and (yprev is None or c[0] >= yprev)]
            if bc is not None:
                used.add(bc[1])
                rank0['twin'] += 1
                if avail and avail[0][1] == bc[1]:
                    rank0['hit'] += 1
                elif avail and bc in avail[:3]:
                    rank0['top3'] += 1
            cls_cnt[best] += 1
            if len(examples[best]) < 6:
                examples[best].append([D, line[:140], bc[3][:140] if bc else None])
            entries.append((ordn, line, yv, bc, best, line[:m.start(3)].replace(Y, 'Y', 1)))
            yprev = yv
        # J008 deletion set within this section: exact renders whose position a year-sorted merge reproduces
        delset = {i for i, e in enumerate(entries) if e[4] in DELCLS}
        for _ in range(50):
            kept = [e for i, e in enumerate(entries) if i not in delset]
            rend = sorted([entries[i] for i in delset], key=lambda e: (e[2], e[3][1]))
            out = []; ri = 0
            for e in kept:
                ky = e[2]
                while ri < len(rend) and ky is not None and rend[ri][2] < ky:
                    out.append(rend[ri]); ri += 1
                out.append(e)
            out.extend(rend[ri:])
            bad = {i for i, e in enumerate(entries) if i in delset and out[i] is not e}
            if not bad:
                break
            # demote the first mismatching rendered entry
            first = min(bad); order_viol += 1
            delset.discard(first)
        else:
            delset = set()
        # flags: one binary decision per candidate of this (D, S) (rendered here or not)
        flags['cands'] += len(cands); flags['rendered'] += len(delset)
        style = collections.Counter(entries[i][5] for i in delset).most_common(1)
        for i in delset:
            e = entries[i]
            if e[5] != style[0][0]:
                flags['style_exceptions'] += 1
            flags['del_' + e[4]] += 1
            p = pos_of(t, e[0])
            if p is None:
                flags['no_span'] += 1; continue
            dele.append((t, e[0], p[1] - p[0], cost_a(*p), cost_b(*p)))
        for i, e in enumerate(entries):
            p = pos_of(t, e[0])
            if p is not None:
                LINES.append((t, e[0], e[4], int(i in delset), p[0], p[1]))
        # cost by class
        for e in entries:
            p = pos_of(t, e[0])
            if p is None:
                continue
            r = cls_cost[e[4]]
            r[0] += 1; r[1] += p[1] - p[0]; r[2] += cost_a(*p); r[3] += cost_b(*p)

# ---------------------------------------------------------------- b./d. year<->year
bd = collections.Counter(); bd_cost = [0, 0, 0.0, 0.0]; bd_ex = []
bnote = re.compile(r'\(\s*(?:b\.|born)\s*' + year_link + r'\s*\)')
for t, (k, L, _) in pages.items():
    if k[0] != 0:
        continue
    y2 = yearval(t)
    for ordn, line, cls in L:
        if cls != 'D':
            continue
        m = y_entry.match(line)
        if not m:
            continue
        rest = m.group(3)
        bm = bnote.search(rest)
        if not bm:
            continue
        bd['deaths_with_b'] += 1
        B = yearval(bm.group(1)); fl = first_link(rest)
        cand = births.get((B, fl), [])
        if not cand:
            bd['no_birth_entry'] += 1; continue
        bd['birth_entry_found'] += 1
        ok = False
        for crest, cline, cD, cord in cand:
            dm = re.search(r'\(\s*(?:d\.|died)\s*' + year_link + r'\s*\)', crest)
            if not dm or yearval(dm.group(1)) != y2:
                continue
            render = crest[:dm.start()] + bm.group(0) + crest[dm.end():]
            if render == rest:
                ok = True; break
            if norm(render) == norm(rest):
                bd['norm_only'] += 1
        if ok:
            bd['exact'] += 1
            p = pos_of(t, ordn)
            if p is not None:
                # deletable part: everything after the date link (the death date itself must still be coded)
                a, b = p
                q = sb.find(b']', a, b)
                a2 = q + 1 if q >= 0 else a
                bd_cost[0] += 1; bd_cost[1] += b - a2; bd_cost[2] += cost_a(a2, b); bd_cost[3] += cost_b(a2, b)
                LINES.append((t, ordn, 'bd', 1, a, b))
            if len(bd_ex) < 6:
                bd_ex.append([t, line[:140]])

# ---------------------------------------------------------------- summaries
H = 0.0; n = sum(deltas.values())
for v in deltas.values():
    H -= v / n * math.log2(v / n)
twins = rank0['twin']; hits = rank0['hit']
j006_bound_bits = hits * (6.7 + H) * 0.6
p = flags['rendered'] / max(flags['cands'], 1)
hb = -(p * math.log2(p) + (1 - p) * math.log2(1 - p)) if 0 < p < 1 else 0.0
flag_bits = flags['cands'] * hb
del_a = sum(d[3] for d in dele); del_b = sum(d[4] for d in dele); del_bytes = sum(d[2] for d in dele)

grp = {}
for g in sorted(grp_bytes):
    lo, hi = grp_span[g]
    grp[g] = dict(pages=grp_pages[g], stream_bytes=grp_bytes[g], span=[lo, hi],
                  cost_a_bytes=round(sum(cost_a(spage[t][0], spage[t][1]) for t in spage if kalkey(t)[0] == g) / 8))
res = dict(
    groups=grp, title_check=dict(tchk), alignment=dict(align), day_lines=day_lines, classes=dict(cls_cnt),
    class_cost={k: dict(lines=v[0], stream_bytes=v[1], cost_a_B=round(v[2] / 8), cost_b_B=round(v[3] / 8))
                for k, v in cls_cost.items()},
    year_entries=ycount,
    j008=dict(deletable_lines=len(dele), stream_bytes=del_bytes, cost_a_B=round(del_a / 8), cost_b_B=round(del_b / 8),
              order_demotions=order_viol, candidates=flags['cands'], rendered=flags['rendered'],
              flag_bits_iid=round(flag_bits), flag_B=round(flag_bits / 8), no_span=flags['no_span'],
              classes=list(DELCLS), flags=dict(flags)),
    bd=dict(counts=dict(bd), deletable_after_date=dict(lines=bd_cost[0], stream_bytes=bd_cost[1],
                                                       cost_a_B=round(bd_cost[2] / 8), cost_b_B=round(bd_cost[3] / 8))),
    j006=dict(twins=twins, rank0_hits=hits, top3_not0=rank0['top3'], H_delta_bits=H,
              delta_top=deltas.most_common(10), bound_B=round(j006_bound_bits / 8),
              bound_with_bd_B=round((j006_bound_bits + bd['exact'] * 6.7 * 0.6) / 8)),
    examples=examples, bd_examples=bd_ex,
)
json.dump(res, open(OUT + '/twins.json', 'w'), indent=1, default=str)
with open(OUT + '/lines.tsv', 'w') as f:
    for d in LINES:
        f.write('%s\t%d\t%s\t%d\t%d\t%d\n' % d)
with open(OUT + '/deletable.tsv', 'w') as f:
    for d in dele:
        f.write('%s\t%d\t%d\t%.1f\t%.1f\n' % d)
print(json.dumps({k: v for k, v in res.items() if 'example' not in k}, indent=1, default=str))
