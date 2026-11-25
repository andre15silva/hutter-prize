#!/usr/bin/env python3
"""h3_table.py <dir>: one TSV row per qeval result under <dir>/*/result.json (slot 04)."""
import glob
import json
import os
import sys

d = sys.argv[1]
cols = ["variant", "phase", "init_kind", "qmax", "wscale", "wscale_qmax", "wscale_mult", "w_off", "a_off",
        "bits_per_tok", "n_scored", "stride", "code_bits_per_w", "code_MB", "clip_frac", "zero_frac", "eval_s"]
print("\t".join(cols))
for f in sorted(glob.glob(os.path.join(d, "*", "result.json"))):
    r = json.load(open(f))
    c = r["config"]
    e = r["evals"][-1]
    cs = r.get("codes") or {}
    off = r.get("off") or {}
    row = [os.path.basename(os.path.dirname(f)), c.get("phase"), c.get("init_kind", "quant"), c.get("qmax", ""),
           c.get("wscale", ""), c.get("wscale_qmax", ""), c.get("wscale_mult", ""),
           "%s/%s" % (off.get("weight", ""), off.get("weight_total", "")),
           "%s/%s" % (off.get("act", ""), off.get("act_total", "")),
           "%.7f" % e["bits_per_tok"], e["n_scored"], e.get("eval_stride", 1),
           "%.4f" % cs["bits_per_weight_pooled"] if cs else "", "%.4f" % cs["code_MB_pooled"] if cs else "",
           "%.5f" % cs["clip_frac"] if cs else "", "%.4f" % cs["frac_zero"] if cs else "", "%.0f" % e.get("eval_s", 0)]
    print("\t".join(str(x) for x in row))
