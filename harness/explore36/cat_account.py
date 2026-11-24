"""Slot 36: bits by coarse stream category in the article zone of slot 09's exact per-byte dump.
Categories by a tiny state machine over the coded stream: inside [[..]] / [..] link, {{..}} template, <..> tag,
'L...N' table markup, digits, words (dictionary codes >= 0x80 and ASCII letters), other.  Usage: python cat_account.py DUMP"""
import sys, numpy as np
dt = np.dtype([('pos','<u4'),('b','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
a = np.memmap(sys.argv[1], dtype=dt, mode='r')
lo = np.searchsorted(a['pos'], 18_930_000)
a = a[lo:]
b = np.asarray(a['b'])
n = len(b)
cat = np.zeros(n, np.int8)   # 0 prose
# bracket depth via cumulative sums
def depth(op, cl):
    d = np.cumsum((b == op).astype(np.int32) - (b == cl).astype(np.int32))
    return d
dsq = depth(ord('['), ord(']'))
dcu = depth(ord('{'), ord('}'))
dang = depth(ord('<'), ord('>'))
dig = (b >= 48) & (b <= 57)
nl = b == 10
# per-line: table lines start with '|' or '!' or 'L' markers? keep simple: line containing '|' at start
line_id = np.cumsum(nl)
first = np.r_[0, np.nonzero(nl)[0] + 1]
first = first[first < n]
lstart = b[first]
tabline = np.isin(lstart, [ord('|'), ord('!'), ord('L')])
tab = tabline[line_id - line_id[0]] if len(first) == line_id[-1] - line_id[0] + 1 else np.zeros(n, bool)
cat[:] = 0
cat[dsq > 0] = 1
cat[dcu > 0] = 2
cat[dang > 0] = 3
cat[tab & (cat == 0)] = 4
cat[dig & (cat == 0)] = 5
names = ['prose', 'link[]', 'template{}', 'tag<>', 'table-line', 'digits(prose)']
fin = np.asarray(a['fin'], np.float64); tf = np.asarray(a['tf'], np.float64); fx = np.asarray(a['fx'], np.float64)
live = (np.asarray(a['fl']) & 1) > 0
tot = fin.sum()
print(f"article zone bytes {n:,}  final {tot/8/1e6:.3f} MB  tf {tf.sum()/8/1e6:.3f} MB  fxcm {fx.sum()/8/1e6:.3f}")
print("cat\tbytes%\tfinal%\tfin_b/B\ttf_b/B\tfx_b/B\tfin-tf MB/482MB")
for k, nm in enumerate(names):
    m = cat == k
    if not m.any(): continue
    print(f"{nm}\t{m.mean()*100:.1f}\t{fin[m].sum()/tot*100:.1f}\t{fin[m].mean():.3f}\t{tf[m].mean():.3f}\t{fx[m].mean():.3f}\t{(fin[m].sum()-tf[m].sum())/8/1e6*482/ (n/1e6):.2f}")
# match length bins
ml = np.asarray(a['ml'])
for lo_, hi_ in [(0,1),(1,8),(8,32),(32,256)]:
    m = (ml >= lo_) & (ml < hi_)
    print(f"matchlen[{lo_},{hi_})\t{m.mean()*100:.1f}%\tfinal {fin[m].sum()/tot*100:.1f}%\tfin {fin[m].mean():.3f}\ttf {tf[m].mean():.3f}\tfx {fx[m].mean():.3f}")
