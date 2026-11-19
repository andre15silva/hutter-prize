#!/usr/bin/env python3
"""Slot 11 family D: bound on choosing the better coder setting per window, sent as side information.
Uses existing 10 % L1 runs (identical coder stream, different settings): l1_progress.tsv gives the coder's
output bytes at every 50,107 stream bytes. For windows of W steps, oracle = sum over windows of the minimum
cost over the chosen set of settings; side info = windows x log2(N) bits (upper bound on its cost).
  python3 oracle_windows.py <runs dir>
"""
import itertools, math, os, sys
import numpy as np
R = sys.argv[1]
runs = {
 'ctl': '02-abl10-fwbitl/ctl', 'nobitl': '02-abl10-fwbitl/02-nobitl', 'nofw': '02-abl10-fwbitl/02-nofw',
 'fxn1': '02-abl10-fxcm/02-fxn1', 'fxn2': '02-abl10-fxcm/02-fxn2', 'nosem': '02-abl10-sem/02-nosem',
 'semq95': '02-abl10-sem/02-semq95', 'tau5': '02-abl10-tau/02-tau5', 'tau6': '02-abl10-tau/02-tau6',
 'bitl300': '06-r10-bitl/06-bitl300', 'bitl2000': '06-r10-bitl/06-bitl2000', 'bitl5000': '06-r10-bitl2/06-bitl5000',
 'bitl15000': '06-r10-bitl2/06-bitl15000', 'fxlite': '06-r10-ctlfx/06-fxlite', 'semdeep': '06-r10-semd/06-semdeep',
 'semfol': '06-r10-semd/06-semfol', 'semq999': '06-r10-semq/06-semq999', 'semsp900': '06-r10-semq/06-semsp900',
 'tmplabst': '10-tmplabst10/10-tmplabst',
}
out = {}
for k, p in runs.items():
    a = np.loadtxt(os.path.join(R, p, 'l1_progress.tsv'), comments='#', usecols=(0, 1), dtype=np.int64)
    out[k] = a
pos = out['ctl'][:, 0]
for k in out:
    assert np.array_equal(out[k][:, 0], pos), k
O = {k: v[:, 1].astype(np.float64) for k, v in out.items()}
names = list(O)
base = O['ctl'][-1]
print('steps', len(pos) - 1, 'ctl bytes', int(base), 'stream bytes', int(pos[-1]))
print('totals:', ', '.join('%s %+d' % (k, int(O[k][-1] - base)) for k in names))
def oracle(sel, W):
    idx = np.arange(0, len(pos), W)
    if idx[-1] != len(pos) - 1:
        idx = np.append(idx, len(pos) - 1)
    c = np.stack([np.diff(O[k][idx]) for k in sel])
    best = c.min(0).sum()
    nwin = c.shape[1]
    side = nwin * math.log2(len(sel)) / 8 if len(sel) > 1 else 0
    return best, side, nwin
for W in (1, 4, 20, 100):
    res = []
    for a in names:
        if a == 'ctl':
            continue
        b, s, n = oracle(['ctl', a], W)
        res.append((b + s - base, a, b - base, s))
    res.sort()
    b, s, n = oracle(names, W)
    print('W=%d steps (%.2f MB stream, %d windows): all %d settings oracle %+d B, side %d B, net %+d B' % (W, W * 0.050107, n, len(names), b - base, s, b + s - base))
    print('   best pairs ctl+x: ' + '; '.join('%s net %+d (oracle %+d, side %d)' % (a, nn, g, s) for nn, a, g, s in res[:6]))
