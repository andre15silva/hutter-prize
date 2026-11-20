"""Slot 21: economics of per-page fxcm gating against a time sink of rate r (KB of S per CPU-hour).
Scale: slot 06's fxlite (fxcm parse-only in all article text) frees 12.4 h for +1.02-1.06 MB on the full stream.
Slice values (fxn2 vs control per page, 30.67 MB of articles) are scaled so the slice total equals 1.04 MB, time
is proportional to stream bytes with the slice total equal to 12.4 h. Ranking: oracle (true page value) or the
2-fold predictor from control-run features (no counterfactual)."""
import numpy as np, sys
P = np.load(sys.argv[1]); s, L, nc, fc, fv = P.T; val = fv - fc
F = {}
# features from the control run need the dump; use a reduced predictor available from P: ctl bits/byte, log length
x1 = fc / L
V_FULL, T_FULL = 1040.0, 12.4   # KB, h
v_kb = val / val.sum() * V_FULL; t_h = L / L.sum() * T_FULL
X = np.column_stack([np.ones_like(L), x1, np.log(L), x1**2])
y = val / L; pred = np.zeros_like(y)
for par in (0, 1):
    tr = (np.arange(len(y)) % 2) != par; te = ~tr
    b = np.linalg.lstsq(X[tr] * np.sqrt(L[tr])[:, None], y[tr] * np.sqrt(L[tr]), rcond=None)[0]; pred[te] = X[te] @ b
extra = sys.argv[2] if len(sys.argv) > 2 else None
rank = {'oracle': y, 'pred(ctl bits/B, len)': pred}
if extra:
    rank['pred(full features)'] = np.load(extra)
for name, score in rank.items():
    o = np.argsort(-score)          # best pages first
    cv = np.cumsum(v_kb[o]); ct = np.cumsum(t_h[o])
    print(name)
    for r in (60, 80, 100, 120, 150, 200, 300):
        g = cv - r * ct               # gain of keeping the top-k pages vs fxlite everywhere
        k = int(np.argmax(g)); best = max(g[k], 0.0)
        allkeep = cv[-1] - r * ct[-1]
        print(f'  sink {r:3d} KB/h: keep-all vs fxlite {allkeep:+7.0f} KB | gated optimum {best:+6.0f} KB keeping '
              f'{ct[k]/T_FULL:5.1%} of fxcm time | gain of gating over best all-or-nothing {best-max(allkeep,0):+5.0f} KB')
