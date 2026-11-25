#!/usr/bin/env python3
"""rx7r_dq.py <cfg.json> (slot 48): upstream's rx7r.py unchanged, with fakequant.install wrapped so that every per-row
weight quantizer then runs dq_fq (env DQ48_MODE dq8|ecsq, DQ48_LAMBDA; DQ48_MODE unset or "none" = upstream scalar
fake quantisation, i.e. the C1 control).  Run from $HP_T3/tree through trun.sh like rx7r.py (copy of slot 23's wrapper)."""
import os
import runpy
import sys

TREE = os.path.join(os.environ["HP_T3"], "tree")
sys.path.insert(0, TREE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rx3  # noqa: E402,F401
import fakequant  # noqa: E402
import dq_fq  # noqa: E402

_orig_install = fakequant.install


def _install(raw_model, verbose=False):
    r = _orig_install(raw_model, verbose=verbose)
    mode = os.environ.get("DQ48_MODE", "none")
    if mode != "none":
        dq_fq.install(raw_model, mode=mode, lam=float(os.environ.get("DQ48_LAMBDA", "0")), verbose=verbose)
    return r


fakequant.install = _install
sys.argv = [os.path.join(TREE, "rx7r.py")] + sys.argv[1:]
runpy.run_path(os.path.join(TREE, "rx7r.py"), run_name="__main__")
