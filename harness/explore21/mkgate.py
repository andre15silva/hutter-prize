"""Slot 21: write gate range files (pages where fxcm goes parse-only) from a page ranking; keep the top pages
holding `keep` of the article bytes, gate the rest. Prints the no-lost-learning prediction from the fxn2 values."""
import sys, numpy as np
P = np.load(sys.argv[1]); score = np.load(sys.argv[2]); keep = float(sys.argv[3]); out = sys.argv[4]
s, L, nc, fc, fv = P.T; val = fv - fc
o = np.argsort(-score); ck = np.cumsum(L[o]) / L.sum()
kept = np.zeros(len(L), bool); kept[o[:np.searchsorted(ck, keep) + 1]] = True
g = ~kept
with open(out, 'w') as f:
    for a, l in zip(s[g].astype(np.int64), L[g].astype(np.int64)):
        f.write(f'{a} {a + l}\n')
print(f'{out}: keep {kept.sum()} pages ({L[kept].sum()/L.sum():.1%} of article bytes), gate {g.sum()} pages '
      f'({L[g].sum():,.0f} B); predicted dB without lost learning {val[g].sum()/8:+,.0f} B '
      f'(fxlite-all would be {val.sum()/8:+,.0f} B in this page set)')
