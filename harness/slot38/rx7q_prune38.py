#!/usr/bin/env python3
"""rx7q_prune38.py <cfg.json>: upstream's rx7q.py with layers / sub-layers / heads removed (prune38.py). Run from
$HP_T3/tree like rx7q.py. The spec is cfg["_slot38"]["spec"] (part of the cfg, hence of rx7q's resume signature).
The init is the unpruned parent (strict load); removal is applied right after the load, before DDP and the
optimizers are built: removed sub-layers are frozen (requires_grad False: DDP and both optimizers skip them),
removed heads are masked at the output-projection input (their tensors get zero gradients)."""
import json
import os
import runpy
import sys

TREE = os.getcwd()
sys.path.insert(0, TREE)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import rx3  # noqa: E402

SPEC = json.load(open(sys.argv[1]))["_slot38"]["spec"]
_orig = rx3.load_init


def load_init(raw, path, strict, device, main):
    r = _orig(raw, path, strict, device, main)
    import prune38
    prune38.install(raw, raw.cfg)
    prune38.set_spec(raw, SPEC)
    n = prune38.freeze(raw, SPEC)
    if main:
        print("prune38: spec %s, %d parameters frozen, %d live" % (SPEC, n, prune38.live_params(raw)), flush=True)
    return r


rx3.load_init = load_init
sys.argv = [os.path.join(TREE, "rx7q.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
