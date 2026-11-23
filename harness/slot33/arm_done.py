#!/usr/bin/env python3
"""arm_done.py <arm_dir>: exit 0 if the arm has nothing left to do (plan finished, stop_step reached, or its state is
at/after cfg stop_at), else 1. Prints the reason."""
import json
import os
import sys

arm = sys.argv[1]
cfg = json.load(open(os.path.join(arm, "cfg.json")))
res = os.path.join(arm, "train", "result.json")
if os.path.exists(res):
    r = json.load(open(res))
    if r.get("done") and (r.get("stop_step") or any(e.get("tag") == "final" for e in r.get("evals", []))):
        print("done: result.json final")
        sys.exit(0)
st = os.path.join(arm, "train", "state", "state.json")
if cfg.get("stop_at") and os.path.exists(st):
    ep = json.load(open(st)).get("epoch")
    if ep is not None and int(ep) >= int(cfg["stop_at"]):
        print("done: state epoch %s >= stop_at %s" % (ep, cfg["stop_at"]))
        sys.exit(0)
print("not done")
sys.exit(1)
