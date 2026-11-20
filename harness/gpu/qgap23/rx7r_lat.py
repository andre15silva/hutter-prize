#!/usr/bin/env python3
"""rx7r_lat.py <cfg.json> (slot 23): upstream's rx7r.py unchanged, with fakequant.install wrapped so that every per-row
weight quantizer then runs the D4-lattice fake quantisation of lattice_fq.py (activation quantizers stay fused scalar).
Env: LAT23_LO / LAT23_HI (box, default -7 / 7); LAT23_RESCALE=1 multiplies the weight scales by 2^-1/4 once (set only
for the init_only run that creates the QAT start state). Run from $HP_T3/tree through trun.sh like rx7r.py."""
import os
import runpy
import sys

TREE = os.path.join(os.environ["HP_T3"], "tree")
sys.path.insert(0, TREE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rx3  # noqa: E402,F401  (sets up sys.path for the trainer tree, as rx7r does)
import fakequant  # noqa: E402
import lattice_fq  # noqa: E402

_orig_install = fakequant.install


def _install(raw_model, verbose=False):
    r = _orig_install(raw_model, verbose=verbose)
    lattice_fq.install(raw_model, lo=float(os.environ.get("LAT23_LO", "-7")), hi=float(os.environ.get("LAT23_HI", "7")),
                       rescale=os.environ.get("LAT23_RESCALE") == "1", verbose=verbose)
    return r


fakequant.install = _install
sys.argv = [os.path.join(TREE, "rx7r.py")] + sys.argv[1:]
runpy.run_path(os.path.join(TREE, "rx7r.py"), run_name="__main__")
