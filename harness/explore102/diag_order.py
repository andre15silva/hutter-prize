# Slot 102 diagnostic: how does order_leader.txt rank relate to the stream page index?
import sys, re, collections
ENW, STREAM, ORDER = sys.argv[1:4]
SEP = b'  L/\xdf\x98N\n'
data = open(ENW, 'rb').read()
id2t = {}; t2id = {}; seq = []
for m in re.finditer(rb'<title>(.*?)</title>\s*<id>(\d+)</id>', data):
    t = m.group(1).decode('utf-8', 'replace'); i = int(m.group(2))
    id2t[i] = t; t2id[t] = i; seq.append(i)
del data
print('raw pages', len(seq))
order = [int(l.split()[1]) for l in open(ORDER)]
rank_of = {p: r for r, p in enumerate(order)}
print('order', len(order), 'distinct', len(set(order)), 'ids in raw', sum(1 for p in order if p in id2t))
sb = open(STREAM, 'rb').read()
seps = []; i = sb.find(SEP)
while i >= 0:
    seps.append(i); i = sb.find(SEP, i + 1)
print('first sep at', seps[0], 'n', len(seps))
titles = []
for a in seps:
    s = a + len(SEP); e = sb.find(b'\n', s, s + 400)
    titles.append(sb[s:e])
# plain-ascii titles that are exact raw titles
hits = []
for k, st in enumerate(titles):
    try:
        t = st.decode('ascii')
    except UnicodeDecodeError:
        continue
    if t in t2id and t2id[t] in rank_of:
        hits.append((k, rank_of[t2id[t]], t))
print('plain hits', len(hits))
d = collections.Counter(r - k for k, r, t in hits)
print('rank-k offsets most common', d.most_common(10))
for x in hits[:10] + hits[len(hits)//2:len(hits)//2+10] + hits[-10:]:
    print(x)
# also: raw-file order index vs k
pos_of = {p: j for j, p in enumerate(seq)}
d2 = collections.Counter(pos_of[t2id[t]] - k for k, r, t in hits)
print('rawpos-k offsets', d2.most_common(5))
