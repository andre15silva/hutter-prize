"""Slot 102: L1_ORDER_IN file that moves the calendar block (KalKey groups 0-7, contiguous in the leader's order)
to the front of the ordered units, so an L1_DUMP run of build 09-ord codes it right after the unordered part.
usage: prep_slice.py ENWIK9 STREAM_FULL ORDER OUTDIR    (writes order_in.txt, slice.env)"""
import sys, re, importlib.util
ENW, STREAM, ORDER, OUT = sys.argv[1:5]
spec = importlib.util.spec_from_file_location('tw', __file__.replace('prep_slice.py', 'twins.py'))
src = open(spec.origin).read().split('# ---------------------------------------------------------------- raw pages')[0]
ns = {}; exec(src.replace('ENW, STREAM, RATE, OUT, ORDER = sys.argv[1:6]', ''), ns)
kalkey, unesc = ns['kalkey'], ns['unesc']
N_REST = 71148
SEP = b'  L/\xdf\x98N\n'
data = open(ENW, 'rb').read()
grp = {}
for m in re.finditer(rb'<title>(.*?)</title>\s*<id>(\d+)</id>', data):
    k = kalkey(unesc(m.group(1).decode('utf-8', 'replace')))
    if k is not None:
        grp[int(m.group(2))] = k[0]
del data
order = [int(l.split()[1]) for l in open(ORDER)]
sb = open(STREAM, 'rb').read()
seps = []; i = sb.find(SEP)
while i >= 0:
    seps.append(i); i = sb.find(SEP, i + 1)
seps.append(len(sb))
# longest run of calendar pages in the ordered part
best = (0, 0, 0); r = N_REST
while r < len(order):
    if order[r] in grp:
        s = r
        while r < len(order) and order[r] in grp:
            r += 1
        if r - s > best[0]:
            best = (r - s, s, r - 1)
    else:
        r += 1
n, R0, R1 = best
from collections import Counter
print('block ranks', R0, R1, 'pages', n, Counter(grp[order[x]] for x in range(R0, R1 + 1)))
# allow up to 3 non-calendar pages inside the block: extend while the next calendar run is close
def cal_bytes(a, b):
    return seps[b] - seps[a - 1]
start, end = seps[R0 - 1], seps[R1]
new_start = seps[N_REST - 1]
print('block stream', start, end, end - start, 'ordered part starts at', new_start)
outside = Counter(grp[p] for x, p in enumerate(order) if p in grp and not (R0 <= x <= R1) and x >= N_REST)
print('calendar pages outside the block (ordered part):', outside)
ids = [order[x] for x in range(R0, R1 + 1)] + [order[x] for x in range(N_REST, R0)]
open(OUT + '/order_in.txt', 'w').write(''.join('%d\n' % p for p in ids))
with open(OUT + '/slice.env', 'w') as f:
    f.write('R0=%d\nR1=%d\nBLOCK_START=%d\nBLOCK_END=%d\nNEW_START=%d\nSTOP_BYTES=%d\n' %
            (R0, R1, start, end, new_start, new_start + (end - start)))
print(open(OUT + '/slice.env').read())
