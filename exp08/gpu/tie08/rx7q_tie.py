#!/usr/bin/env python3
"""rx7q_tie.py <cfg.json>: upstream's rx7q.py with weight-tied layers (slot 08).

Run from $HP_T3/tree through trun.sh exactly like rx7q.py. TIE08_LAYOUT (T2 | T2M | T4) selects the partner layers;
after every rx3.load_init (the init, before optimizers, DDP and any resume) the partner matrices become the anchor's
nn.Parameter (tie08.tie_parameters). Requires an init whose partners are already identical (tie08.py init).
Everything else - schedule, optimizers, resume, saving, in-run evaluation - is rx7q.py unchanged; saved model.tch files
hold identical copies under both names, so they load strictly into the untied model (rx3a.py evaluates them as is).
"""
import os
import runpy
import sys

TREE = os.getcwd()
sys.path.insert(0, TREE)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import rx3  # noqa: E402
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
