#!/usr/bin/env python3
"""verdict.py [runs dir]: CE of the t2 (tied) and u2 (untied, same start) arms at every common evaluation, eval0, and
the verdict against T2's break-even (+0.064 bits/token; exact, tie08.py bytes)."""
import json
import os
import sys
R = sys.argv[1] if len(sys.argv) > 1 else "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/runs/08-tie/full"
BE = 0.064
out = {}
for arm in ("t2", "u2"):
    a = os.path.join(R, arm)
    d = {}
    try:
        d["eval0"] = json.load(open(os.path.join(a, "eval0", "result.json")))["evals"][-1]["bits_per_tok"]
    except Exception:
        pass
    try:
        for e in json.load(open(os.path.join(a, "train", "result.json")))["evals"]:
            d["e%g" % e["epoch"]] = e["bits_per_tok"]
    except Exception:
        pass
    out[arm] = d
print(json.dumps(out, indent=1))
for k in sorted(set(out["t2"]) & set(out["u2"])):
    g = out["t2"][k] - out["u2"][k]
    print("%-6s t2 %.5f  u2 %.5f  t2-u2 %+.5f  (break-even +%.3f: %s)" % (k, out["t2"][k], out["u2"][k], g, BE,
          "below" if g < BE else "ABOVE"))
print("parent (shipped de-quantized, bf16 recovery start) for context: 1.3477")
