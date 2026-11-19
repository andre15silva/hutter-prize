#!/usr/bin/env python3
"""rx7q_hnm.py <cfg.json>: upstream's rx7q.py with the hashed n-gram memory of hnm08.py installed right after
rx3.build_model (before arch.install, load_init, optimizers, DDP, resume). HNM08_K / HNM08_D select the size.
Everything else is rx7q.py unchanged, including the in-run evaluations (rx3.full_eval on the same model)."""
import os
import runpy
import sys

TREE = os.getcwd()
sys.path.insert(0, TREE)
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import rx3  # noqa: E402
import hnm08  # noqa: E402

K = int(os.environ["HNM08_K"])
D = int(os.environ["HNM08_D"])
_orig = rx3.build_model


def build_model(cfgj, phase, device, main):
    raw, cfg = _orig(cfgj, phase, device, main)
    hnm08.install(raw, cfg, K, D, verbose=main)
    return raw, cfg


rx3.build_model = build_model
sys.argv = [os.path.join(TREE, "rx7q.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
