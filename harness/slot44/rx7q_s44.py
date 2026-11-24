#!/usr/bin/env python3
"""rx7q_s44.py <cfg.json>: upstream's rx7q.py with slot 44's arm (cfg["_slot44"], see s44.py). Run from $HP_T3/tree
like rx7q.py. The changes are applied right after the init checkpoint is loaded (new parameters get
function-preserving values; tieK ties partners of a tied init) and by wrapping pysrc.optimizer.make_optimizers
(adm, wd). An arm without "_slot44" (or with an empty spec) runs rx7q unchanged."""
import json
import os
import runpy
import sys

TREE = os.getcwd()
sys.path.insert(0, TREE)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, HERE)
sys.path.insert(2, os.path.join(os.path.dirname(HERE), "slot33"))
import rx3  # noqa: E402
import s44  # noqa: E402

CFG = json.load(open(sys.argv[1]))
S44 = CFG.get("_slot44") or {}
MAIN = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))) == 0
if "tieK" in s44.parse_spec(S44):
    import tie44  # noqa: E402,F401  (registers layout T2K in tie08)

_orig = rx3.load_init


def load_init(raw, path, strict, device, main):
    r = _orig(raw, path, strict, device, main)
    if len(getattr(raw, "blocks", [])) == 16 and getattr(raw, "_v7_arch", None) is not None:
        s44.install_model(raw, CFG, main)
    return r


rx3.load_init = load_init
s44.patch_optimizers(S44, MAIN)
sys.argv = [os.path.join(TREE, "rx7q.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
