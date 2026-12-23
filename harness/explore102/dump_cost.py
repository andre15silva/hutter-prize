#!/usr/bin/env python3
"""Slot 102: exact cold-slice costs of the calendar lines (J008), calibrated to the warm leader run.

usage: dump_cost.py DUMP STREAM_FULL SLICE_ENV LINES_TSV STREAM_RATE_TSV
  DUMP       l1_dump.bin of build 09-ord with L1_ORDER_IN = slice/order_in.txt (calendar block moved to the front)
  LINES_TSV  twins.py lines.tsv: title, ordinal, class, deleted, start, end (offsets in the leader's stream)
Calibration: warm cost (leader's exact 0.1 % window costs, uniform inside a window) / cold cost (dump) over the
same bytes, per KalKey group span (years 294.23-300.10 MB incl. decades etc.; days 300.36-303.99 MB).
"""
import sys, collections
import numpy as np

DUMP, STREAM, SENV, LINES, RATE = sys.argv[1:6]
env = dict(l.strip().split('=') for l in open(SENV) if '=' in l)
BS, BE, NS = int(env['BLOCK_START']), int(env['BLOCK_END']), int(env['NEW_START'])
dt = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
raw = np.fromfile(DUMP, dtype='u1')
d = raw[:raw.size // 24 * 24].view(dt)   # a dump still being written may end mid-record
print('dump records', len(d), 'first pos', d['pos'][0], 'last pos', d['pos'][-1])
assert (np.diff(d['pos'].astype(np.int64)) == 1).all(), 'dump positions not contiguous'
p0 = int(d['pos'][0])
sb = np.memmap(STREAM, dtype='u1', mode='r')
# The 09-ord build's stream is not byte-identical to the leader's (it lacks the alias-substring dedup inside link
# lines, and its header differs), but the line structure is the same. Find the block start by its first 256 bytes,
# then map leader lines to dump lines by line index inside the block.
lo = max(0, NS - p0 - 2_000_000); hi = min(len(d), NS - p0 + 2_000_000)
k = d['c'][lo:hi].tobytes().find(np.asarray(sb[BS:BS + 256]).tobytes())
assert k >= 0, 'block start not found in the dump'
print('block starts in the dump at', lo + k + p0, '(NEW_START from the leader stream:', NS, ')')
NS = lo + k + p0
DB = d['c'][NS - p0:].tobytes()                      # dump bytes from the block start on
LB = np.asarray(sb[BS:BE]).tobytes()
def starts(b):
    a = np.frombuffer(b, dtype='u1')
    return np.concatenate([[0], np.nonzero(a == 10)[0] + 1]).astype(np.int64)
lsL, lsD = starts(LB), starts(DB)
nl = min(len(lsL), len(lsD)) - 1                      # complete lines available in both
# sanity: the first 3 bytes of mapped lines agree
chk = np.mean([LB[lsL[i]:lsL[i] + 3] == DB[lsD[i]:lsD[i] + 3] for i in range(0, nl, 97)])
print('leader block lines', len(lsL) - 1, 'dump block lines (complete)', len(lsD) - 1, 'line-head agreement', round(chk, 4))
assert chk > 0.97, 'line mapping broken'
covered_end = BS + int(lsL[nl])                         # leader offset up to which the dump covers whole lines
print('dump covers the block up to leader offset', covered_end, 'of', BE, '(%.1f %%)' % (100 * (covered_end - BS) / (BE - BS)))
cum = {k: np.concatenate([[0.0], np.cumsum(d[k][NS - p0:].astype(np.float64))]) for k in ('fin', 'tf', 'fx', 'pp')}


def dmap(x):                    # leader offset (inside the block, at or inside a line) -> dump offset (block-relative)
    r = x - BS
    i = int(np.searchsorted(lsL, r, side='right') - 1)
    i = min(i, nl)
    return int(lsD[i]) + min(r - int(lsL[i]), int(lsD[i + 1] - lsD[i]) if i < nl else 0)


def coldd(da, db, k='fin'):     # dump block-relative offsets
    return cum[k][db] - cum[k][da]


def cold(a, b, k='fin'):        # a, b: leader stream offsets inside the block
    a = min(max(a, BS), covered_end); b = min(max(b, BS), covered_end)
    return coldd(dmap(a), dmap(b), k)


n = covered_end - BS


rows = [l.split('\t') for l in open(RATE) if l[:1].isdigit()]
wf = np.array([int(r[0]) for r in rows]); wt = np.array([int(r[1]) for r in rows])
wo = np.array([float(r[2]) for r in rows]) * 8
wr = wo / (wt - wf); wc = np.concatenate([[0.0], np.cumsum(wo)])


def C(x):
    w = np.searchsorted(wf, x, side='right') - 1
    return wc[w] + (x - wf[w]) * wr[w]


def warm(a, b):
    return C(b) - C(a)


spans = {'block': (BS, BS + n), 'years+dec+cent (294.23-300.36)': (BS, 300361799),
         'days (300.36-303.99)': (300361799, 303991325), 'months..births-in (303.99-304.32)': (303991325, BE)}
ratio = {}
for k, (a, b) in spans.items():
    if b > BS + n:
        b = BS + n
    if a >= b:
        print('%-36s not covered yet' % k); ratio[k] = float('nan'); continue
    w, c = warm(a, b), cold(a, b)
    ratio[k] = w / c if c else float('nan')
    print('%-36s bytes %10d  warm %9.0f B  cold %9.0f B  warm/cold %.3f  (cold tf %.0f fx %.0f pp %.0f B)' % (
        k, b - a, w / 8, c / 8, ratio[k], cold(a, b, 'tf') / 8, cold(a, b, 'fx') / 8, cold(a, b, 'pp') / 8))
r_day = ratio['days (300.36-303.99)']; r_year = ratio['years+dec+cent (294.23-300.36)']

agg = collections.defaultdict(lambda: np.zeros(8))
allw = collections.Counter()   # warm window price of every line, covered or not
for l in open(LINES):
    t, o, cls, dl, a, b = l.rstrip('\n').split('\t')
    a, b, dl = int(a), int(b), int(dl)
    allw[(cls, dl)] += warm(a, b)
    if not (BS <= a and b <= covered_end):
        continue
    # sub-spans on the dump's bytes: s1 = after the first ']' (date/year link), s2 = after the next ']' (the name)
    da, db = dmap(a), dmap(b)
    seg = DB[da:db]
    i1 = seg.find(b']'); s1 = da + i1 + 1 if i1 >= 0 else da
    i2 = seg.find(b']', i1 + 1) if i1 >= 0 else -1; s2 = da + i2 + 1 if i2 >= 0 else s1
    key = (cls, dl)
    v = agg[key]
    v += np.array([1, b - a, coldd(da, db), warm(a, b), coldd(da, s1), coldd(s1, s2), coldd(s2, db), coldd(da, db, 'tf')])
print()
print('%-14s %7s %9s %9s %9s %9s | per line bits: %6s %6s %6s %6s' % ('class,deleted', 'lines', 'bytes', 'coldB', 'warmwinB',
      'calibB', 'all', 'date', 'name', 'rest'))
tot = collections.Counter()
for key in sorted(agg):
    v = agg[key]
    r = r_year if key[0] == 'bd' else r_day
    cal = v[2] * r
    print('%-14s %7d %9d %9.0f %9.0f %9.0f | %6.1f %6.1f %6.1f %6.1f' % (
        '%s,%d' % key, v[0], v[1], v[2] / 8, v[3] / 8, cal / 8, v[2] / v[0], v[4] / v[0], v[5] / v[0], v[6] / v[0]))
    if key[1] == 1:
        tot['cold'] += v[2]; tot['cal'] += cal; tot['lines'] += v[0]
        tot['cov_' + ('bd' if key[0] == 'bd' else 'day')] += v[3]
        tot['all_' + ('bd' if key[0] == 'bd' else 'day')] += allw[key]
        if key[0] == 'bd':
            tot['bd_after_date_cold'] += v[5] + v[6]; tot['bd_after_date_cal'] += (v[5] + v[6]) * r
        else:
            tot['day_cold'] += v[2]; tot['day_cal'] += cal
print()
fd = tot['cov_day'] / tot['all_day'] if tot['all_day'] else 0; fb = tot['cov_bd'] / tot['all_bd'] if tot['all_bd'] else 0
print('coverage of the deletable sets (by window price): day lines %.3f, b./d. lines %.3f' % (fd, fb))
if fd < 1 or fb < 1:
    print('extrapolating the covered part to the whole set')
    tot['day_cal'] /= max(fd, 1e-9); tot['bd_after_date_cal'] /= max(fb, 1e-9)
    tot['day_cold'] /= max(fd, 1e-9); tot['bd_after_date_cold'] /= max(fb, 1e-9)
J = (tot['day_cal'] + tot['bd_after_date_cal']) / 8
print('J008 deletable: day lines calibrated %.0f B (cold %.0f B); b./d. after-date calibrated %.0f B (cold %.0f B)' % (
    tot['day_cal'] / 8, tot['day_cold'] / 8, tot['bd_after_date_cal'] / 8, tot['bd_after_date_cold'] / 8))
print('J008 kill test: %.1f KB - 11 KB = %.1f KB vs 25 KB -> %s' % (J / 1000, J / 1000 - 11,
      'PASS' if J / 1000 - 11 >= 25 else 'KILL'))
