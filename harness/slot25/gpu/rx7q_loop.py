#!/usr/bin/env python3
"""rx7q_loop.py <cfg.json>: upstream's rx7q.py with slot 25's looped depth (loop25.py) installed.

The cfg key "loop25": {"ops": "<spec>", "gscale": <float>, "ckpt": <bool>} selects the extra passes (it is part of the cfg, hence of the
run's record; rx7q ignores unknown keys). loop25.patch() wraps arch.install, so the loops exist before load_init (the
init must already hold the loop parameters: loop25.py init), before the optimizers, DDP, compile and any resume.
Everything else - schedule, data order, optimizers, saving, in-run evaluation (rx3.full_eval on the same model) - is
rx7q.py unchanged. Run from $HP_T3/tree through trun.sh exactly like rx7q.py.
"""
import json
import os
import runpy
import sys

TREE = os.getcwd()
sys.path.insert(0, TREE)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import rx3  # noqa: E402,F401  (puts the trainer tree on sys.path; arch.py imports pysrc.model)
import loop25  # noqa: E402

_c = json.load(open(sys.argv[1])).get("loop25") or {}
assert _c.get("ops"), "rx7q_loop.py: cfg has no loop25.ops"
loop25.patch(_c["ops"], float(_c.get("gscale", 10.0)), bool(_c.get("ckpt", False)))
sys.argv = [os.path.join(TREE, "rx7q.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
