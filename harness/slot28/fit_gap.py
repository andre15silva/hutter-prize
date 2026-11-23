import json, sys, math
import numpy as np
ctl = {}
for l in open(sys.argv[1]):
    r = json.loads(l)
    if "train/loss" in r: ctl[r["step"]] = r["train/loss"]
for arm in sys.argv[2:]:
    d = {}
    for l in open(arm + "/train/log.jsonl"):
        r = json.loads(l)
        if "train/loss" in r: d[r["step"]] = r["train/loss"]
    st = np.array(sorted(s for s in d if s in ctl and s >= 400), float)
    g = np.array([(d[s] - ctl[s]) / math.log(2) for s in st])   # bits/token
    # per-epoch means
    ep = {e: g[(st > 544 * (e - 1)) & (st <= 544 * e)].mean() for e in range(1, 6) if ((st > 544*(e-1)) & (st <= 544*e)).any()}
    print(arm.split("/")[-1], "epoch mean gap (bits):", {e: round(v, 4) for e, v in ep.items()})
    m = st >= 600
    t, y = st[m], g[m]
    res = []
    for tau in np.linspace(100, 6000, 400):          # c + a exp(-t/tau)
        X = np.c_[np.ones_like(t), np.exp(-t / tau)]
        b, rss = np.linalg.lstsq(X, y, rcond=None)[:2]
        res.append((float(rss[0]), "exp", tau, b))
    for k in np.linspace(0.05, 3, 300):              # c + a t^-k
        X = np.c_[np.ones_like(t), t ** -k]
        b, rss = np.linalg.lstsq(X, y, rcond=None)[:2]
        res.append((float(rss[0]), "pow", k, b))
    for form in ("exp", "pow"):
        best = min(r for r in res if r[1] == form)
        rss, f, p, b = best
        pred = lambda T: b[0] + b[1] * (math.exp(-T / p) if f == "exp" else T ** -p)
        print("  %s param %.3g rss %.4g asymptote %+.4f  pred e16 (step 8713) %+.4f  e60 %+.4f" % (f, p, rss, b[0], pred(8713), pred(32682)))
    # pure power law without asymptote floor: y = a t^-k
    k, a = np.polyfit(np.log(t), np.log(np.clip(y, 1e-4, None)), 1)
    print("  pure power (c=0): slope %.3f  pred e16 %+.4f e60 %+.4f" % (k, math.exp(a) * 8713 ** k, math.exp(a) * 32682 ** k))
