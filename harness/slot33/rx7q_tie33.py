#!/usr/bin/env python3
"""rx7q_tie33.py <cfg.json>: upstream's rx7q.py with weight-tied layers at any width (slot 08's rx7q_tie.py with the
full model's tied set by name, tie33.py). Run from $HP_T3/tree like rx7q.py, with TIE08_LAYOUT=T2. Requires an init
whose partners are identical (tie33.py init / scratch). Saved model.tch files hold identical copies under both
names, so they load strictly into the untied model."""
import os
import runpy
import sys

TREE = os.getcwd()
sys.path.insert(0, TREE)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import rx3  # noqa: E402
import tie33  # noqa: E402  (patches tie08.is_tied_name)
import tie08  # noqa: E402

LAYOUT = os.environ.get("TIE08_LAYOUT", "")
_orig = rx3.load_init


def load_init(raw, path, strict, device, main):
    r = _orig(raw, path, strict, device, main)
    if LAYOUT and len(getattr(raw, "blocks", [])) == 16:
        tie08.tie_parameters(raw, LAYOUT, verbose=main)
    return r


rx3.load_init = load_init
sys.argv = [os.path.join(TREE, "rx7q.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
