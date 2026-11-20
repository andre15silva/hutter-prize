"""Slot 21: (a) gating curve vs granularity (fixed chunks inside the article zone), (b) gating by a predictor
that comp9 could compute without the counterfactual (control-run per-expert costs), 2-fold cross-fitted."""
import sys, numpy as np
SEP = b'  L/\xdf\x98N\n'
dt = np.dtype([('pos','<u4'),('c','u1'),('fl','u1'),('mb','u1'),('ml','u1'),('fin','<f4'),('tf','<f4'),('fx','<f4'),('pp','<f4')])
LO = 18_930_000
ctl = np.fromfile(sys.argv[1], dtype=dt); var = np.fromfile(sys.argv[2], dtype=dt)
n = min(len(ctl), len(var)); ctl = ctl[LO:n]; var = var[LO:n]
d = (var['fin'].astype(np.float64) - ctl['fin'])
tot = d.sum()
def curve(val, w, label):
    dens = val / np.maximum(w, 1); o = np.argsort(dens, kind='stable')
    cw = np.cumsum(w[o]) / w.sum(); cv = np.cumsum(val[o]) / tot
    print(f'{label:28s} ' + ' '.join(f'{f:.1f}:{cv[np.searchsorted(cw, f)]:.3f}' for f in (0.1,0.2,0.3,0.4,0.5)))
def chunks(k):
    m = (len(d) // k) * k
    return d[:m].reshape(-1, k).sum(1), np.full(m // k, k, dtype=np.float64)
print('oracle, value lost when the lowest-value fraction of bytes is gated off (fixed chunks):')
for k in (256, 1024, 4096, 16384, 65536):
    v, w = chunks(k); curve(v, w, f'chunk {k}')
# pages
b = ctl['c'].tobytes(); st = []
i = b.find(SEP)
while i >= 0: st.append(i + len(SEP)); i = b.find(SEP, i + len(SEP))
st = np.array(st)
cum = lambda x: np.concatenate([[0.], np.cumsum(x.astype(np.float64))])
C = {k: cum(ctl[k]) for k in ('fin','tf','fx','pp')}; CD = cum(d)
s, e = st[:-1], st[1:]; L = (e - s).astype(np.float64)
val = CD[e] - CD[s]
F = {k: (C[k][e] - C[k][s]) / L for k in C}
curve(val, L, 'pages, oracle')
# predictor: least squares of value density on features, 2-fold by page parity
X = np.column_stack([np.ones_like(L), F['fin'], F['tf'], F['fx'], F['pp'], F['fx']-F['tf'], F['fx']-F['fin'], np.log(L),
                     F['tf']-F['fin'], (F['fx']-F['tf'])**2])
y = val / L
pred = np.zeros_like(y)
for par in (0, 1):
    tr = (np.arange(len(y)) % 2) != par; te = ~tr
    beta = np.linalg.lstsq(X[tr] * np.sqrt(L[tr])[:, None], y[tr] * np.sqrt(L[tr]), rcond=None)[0]
    pred[te] = X[te] @ beta
o = np.argsort(pred); cw = np.cumsum(L[o]) / L.sum(); cv = np.cumsum(val[o]) / tot
print(f'{"pages, predictor (2-fold)":28s} ' + ' '.join(f'{f:.1f}:{cv[np.searchsorted(cw, f)]:.3f}' for f in (0.1,0.2,0.3,0.4,0.5)))
print('corr(pred, true density) = %.3f' % np.corrcoef(pred, y)[0, 1])
for name in ('fin','tf','fx','pp'):
    print(f'  corr(true density, {name} bits/byte) = {np.corrcoef(F[name], y)[0,1]:+.3f}')
print(f'  corr(true density, fx-tf) = {np.corrcoef(F["fx"]-F["tf"], y)[0,1]:+.3f}')
# chunk predictor at 4096
k = 4096; m = (len(d)//k)*k
Fk = {kk: ctl[kk][:m].astype(np.float64).reshape(-1, k).mean(1) for kk in ('fin','tf','fx','pp')}
vk = d[:m].reshape(-1, k).sum(1); wk = np.full(len(vk), float(k))
Xk = np.column_stack([np.ones_like(vk), Fk['fin'], Fk['tf'], Fk['fx'], Fk['pp'], Fk['fx']-Fk['tf'], (Fk['fx']-Fk['tf'])**2, Fk['tf']-Fk['fin']])
yk = vk / k; pk = np.zeros_like(yk)
for par in (0, 1):
    tr = (np.arange(len(yk)) // 64 % 2) != par; te = ~tr
    beta = np.linalg.lstsq(Xk[tr], yk[tr], rcond=None)[0]; pk[te] = Xk[te] @ beta
o = np.argsort(pk); cw = np.cumsum(wk[o]) / wk.sum(); cv = np.cumsum(vk[o]) / tot
print(f'{"chunk 4096, predictor":28s} ' + ' '.join(f'{f:.1f}:{cv[np.searchsorted(cw, f)]:.3f}' for f in (0.1,0.2,0.3,0.4,0.5)))
