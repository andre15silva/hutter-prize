import json, glob, os, statistics as st
R = '/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/s32/'
rows = {}
for f in sorted(glob.glob(R + '*.json')):
    r = json.load(open(f)); t = os.path.basename(f)[:-5]
    rows[t] = r
    print(f"{t:12s} params {r['params']:7d} ep {r['args']['epochs']:2d} final {r['final_bits']:.5f}  h {r['elapsed']/3600:.2f}")
def grp(prefixes):
    v = [rows[t]['final_bits'] for t in rows if any(t == p for p in prefixes)]
    return v
base = grp(['base0', 'base1', 'base2', 'base3', 'baseS'])
mb = st.mean(base); sb = st.stdev(base) if len(base) > 1 else float('nan')
print(f"\nbase n={len(base)} mean {mb:.5f} sd {sb:.5f}")
for name, ts in [('sconv', ['sconv', 'sconv1', 'sconv2']), ('canonboth', ['canonboth', 'canonboth1']),
                 ('gatehead', ['gatehead', 'gatehead1']), ('combo', ['combo0', 'combo1']), ('sconvres', ['sconvres0'])]:
    v = grp(ts)
    if v:
        m = st.mean(v)
        print(f"{name:10s} n={len(v)} mean {m:.5f} d {m-mb:+.5f} ({100*(m-mb)/mb:+.2f} %)  z~{(m-mb)/(sb*(1/len(v)+1/len(base))**.5):+.1f}  {['%.5f'%x for x in v]}")
