#!/usr/bin/env python3
"""cool106_sum.py (slot 106, J027 step 2): e16 vs cooled wd0-ctl gaps (k10, k20) and the pooled shrink -> cool106.json."""
import json
R = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs"
O = R + "/106-gates"
SRC = {"wd0": R + "/44-ladder/%s/wd0/train/result.json", "ctl": R + "/33-ladder/%s/ftlr0.0005/ctl/train/result.json"}
out = {}
for r in ("k10", "k20"):
    e16 = {a: [e["bits_per_tok"] for e in json.load(open(SRC[a] % r))["evals"] if e.get("epoch") == 16][0] for a in SRC}
    cool = {a: {str(e["epoch"]): e["bits_per_tok"] for e in json.load(open("%s/cool/%s_%s/train/result.json" % (O, r, a)))["evals"]}
            for a in SRC}
    g16, g1, g2 = e16["wd0"] - e16["ctl"], cool["wd0"]["1"] - cool["ctl"]["1"], cool["wd0"]["2"] - cool["ctl"]["2"]
    out[r] = dict(e16=e16, cool=cool, g16=g16, g_c1=g1, g_c2=g2, shrink=1 - g2 / g16)
    print("%s gap e16 %+.6f  cool e1 %+.6f  cool e2 %+.6f  shrink %.1f %%" % (r, g16, g1, g2, 100 * (1 - g2 / g16)))
out["pooled_shrink"] = 1 - (out["k10"]["g_c2"] + out["k20"]["g_c2"]) / (out["k10"]["g16"] + out["k20"]["g16"])
print("pooled shrink %.1f %%" % (100 * out["pooled_shrink"]))
json.dump(out, open(O + "/cool106.json", "w"), indent=1)
