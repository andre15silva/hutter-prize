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
d = np.fromfile(DUMP, dtype=dt)
print('dump records', len(d), 'first pos', d['pos'][0], 'last pos', d['pos'][-1])
assert (np.diff(d['pos'].astype(np.int64)) == 1).all(), 'dump positions not contiguous'
p0 = int(d['pos'][0])
sb = np.memmap(STREAM, dtype='u1', mode='r')
n = min(BE - BS, int(d['pos'][-1]) + 1 - NS)
cold_c = d['c'][NS - p0: NS - p0 + n]
same = (cold_c == np.asarray(sb[BS:BS + n]))
print('block bytes covered', n, 'of', BE - BS, '; bytes equal to the leader stream:', same.mean())
fin = d['fin'].astype(np.float64)
cum = {k: np.concatenate([[0.0], np.cumsum(d[k].astype(np.float64))]) for k in ('fin', 'tf', 'fx', 'pp')}


def cold(a, b, k='fin'):        # a, b: leader stream offsets inside the block
    a = min(max(a, BS), BS + n); b = min(max(b, BS), BS + n)
    ia, ib = a - BS + NS - p0, b - BS + NS - p0
    return cum[k][ib] - cum[k][ia]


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
    w, c = warm(a, b), cold(a, b)
    ratio[k] = w / c if c else float('nan')
    print('%-36s bytes %10d  warm %9.0f B  cold %9.0f B  warm/cold %.3f  (cold tf %.0f fx %.0f pp %.0f B)' % (
        k, b - a, w / 8, c / 8, ratio[k], cold(a, b, 'tf') / 8, cold(a, b, 'fx') / 8, cold(a, b, 'pp') / 8))
r_day = ratio['days (300.36-303.99)']; r_year = ratio['years+dec+cent (294.23-300.36)']

S = np.asarray(sb[BS:BE])
agg = collections.defaultdict(lambda: np.zeros(8))
for l in open(LINES):
    t, o, cls, dl, a, b = l.rstrip('\n').split('\t')
    a, b, dl = int(a), int(b), int(dl)
    if not (BS <= a and b <= BS + n):
        continue
    # sub-spans: s1 = after the first ']' (the date/year link), s2 = after the next ']' (usually the name link)
    seg = S[a - BS:b - BS].tobytes()
    i1 = seg.find(b']'); s1 = a + i1 + 1 if i1 >= 0 else a
    i2 = seg.find(b']', i1 + 1) if i1 >= 0 else -1; s2 = a + i2 + 1 if i2 >= 0 else s1
    key = (cls, dl)
    v = agg[key]
    v += np.array([1, b - a, cold(a, b), warm(a, b), cold(a, s1), cold(s1, s2), cold(s2, b), cold(a, b, 'tf')])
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
        if key[0] == 'bd':
            tot['bd_after_date_cold'] += v[5] + v[6]; tot['bd_after_date_cal'] += (v[5] + v[6]) * r
        else:
            tot['day_cold'] += v[2]; tot['day_cal'] += cal
print()
J = (tot['day_cal'] + tot['bd_after_date_cal']) / 8
print('J008 deletable: day lines calibrated %.0f B (cold %.0f B); b./d. after-date calibrated %.0f B (cold %.0f B)' % (
    tot['day_cal'] / 8, tot['day_cold'] / 8, tot['bd_after_date_cal'] / 8, tot['bd_after_date_cold'] / 8))
print('J008 kill test: %.1f KB - 11 KB = %.1f KB vs 25 KB -> %s' % (J / 1000, J / 1000 - 11,
      'PASS' if J / 1000 - 11 >= 25 else 'KILL'))
