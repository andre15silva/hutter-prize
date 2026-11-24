#!/usr/bin/env python3
"""rx7r_wd.py <cfg.json> (slot 46, arm wd0): upstream's rx7r.py unchanged, with the Muon weight decay taken from the
config key "hp_muon_wd" instead of rx7r's hard-coded 0.1.

rx7r builds MuonConfig(weight_decay=0.1) for the QAT phase (rx7r.py ~l.386), and fastmuon.FastMuon.step applies it as
p *= 1 - lr*wd on every Muon (block-matrix) parameter, lr = the scheduled group lr. A carried or resumed optimizer state
also restores weight_decay inside param_groups, so the override is applied at every step: FastMuon.step sets
group["weight_decay"] = hp_muon_wd for all groups before the update. Without the key this is rx7r.py exactly.
AdamW groups (embeddings, head, scales; wd 0.01) are not touched.
"""
import json
import os
import runpy
import sys

TREE = os.path.join(os.environ["HP_T3"], "tree")
sys.path.insert(0, TREE)
cfg = json.load(open(sys.argv[1]))
wd = cfg.get("hp_muon_wd")
if wd is not None:
    assert cfg.get("fastmuon"), "hp_muon_wd needs fastmuon (the plain Muon path is not patched)"
    import rx3  # noqa: F401  (sets up sys.path for the trainer tree, as rx7r does)
    import fastmuon
    _orig = fastmuon.FastMuon.step
    _said = [False]

    def step(self, closure=None):
        for g in self.param_groups:
            g["weight_decay"] = float(wd)
        if not _said[0] and int(os.environ.get("RANK", "0")) == 0:
            print("rx7r_wd: Muon weight_decay forced to %g in %d param groups" % (float(wd), len(self.param_groups)), flush=True)
            _said[0] = True
        return _orig(self, closure)

    fastmuon.FastMuon.step = step
sys.argv = [os.path.join(TREE, "rx7r.py")] + sys.argv[1:]
runpy.run_path(os.path.join(TREE, "rx7r.py"), run_name="__main__")
