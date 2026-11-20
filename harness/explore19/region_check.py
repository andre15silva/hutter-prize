"""Page segment offsets in an L1 dump: where the k-th page after LO starts (to check that M units fit before STOP)."""
import sys
import numpy as np
SEP = b'  L/\xdf\x98N\n'
dt = np.dtype([('pos', '<u4'), ('c', 'u1'), ('fl', 'u1'), ('mb', 'u1'), ('ml', 'u1'),
               ('fin', '<f4'), ('tf', '<f4'), ('fx', '<f4'), ('pp', '<f4')])
d = np.memmap(sys.argv[1], dtype=dt, mode='r')
b = np.ascontiguousarray(d['c']).tobytes()
starts = []; i = b.find(SEP)
while i >= 0:
    starts.append(i + len(SEP)); i = b.find(SEP, i + 1)
starts = np.array(starts)
print('pages (separators):', len(starts), 'dump bytes', len(b))
for lo in (15_282_095, 18_930_000):
    k = np.searchsorted(starts, lo)
    print(f'first page start >= {lo:,}: index {k}, offset {starts[k]:,}')
    for m in (6000, 6400, 7000, 7600):
        if k + m < len(starts):
            print(f'  +{m} pages -> {starts[k+m]:,}')
