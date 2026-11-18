#!/usr/bin/env python3
"""mkcfg.py <template.json> <out.json> [<python statements on the dict c>]

A run configuration from one of upstream's executed chain configurations (training/tf/3_train/chain/*.json),
as reproduce.sh's `cfg` does it: every "<W>" in a string is replaced by $W (if set), then the statements are
executed on the dict `c` (e.g. 'c["out"]="/x"; c["epochs"]=8').  The statements are recorded in the output
under "_hp_edit" (unknown keys are ignored by the trainer scripts), so every deviation from the template is on file.
"""
import json
import os
import sys

src, dst = sys.argv[1], sys.argv[2]
expr = sys.argv[3] if len(sys.argv) > 3 else ""
w = os.environ.get("W", "<W>")


def sub(o):
    if isinstance(o, dict):
        return {k: sub(v) for k, v in o.items()}
    if isinstance(o, list):
        return [sub(v) for v in o]
    return o.replace("<W>", w) if isinstance(o, str) else o


c = sub(json.load(open(src)))
if expr:
    exec(expr)
c["_hp_edit"] = {"template": os.path.basename(src), "statements": expr}
json.dump(c, open(dst, "w"), indent=1)
