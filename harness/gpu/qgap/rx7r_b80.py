#!/usr/bin/env python3
"""rx7r_b80.py <cfg.json> (slot 80, QAT bundle): upstream's rx7r.py with two recipe add-ons stacked, both read from
the run's own cfg.json so the configuration file is the full record of the run:

  cfg["hp_muon_wd"]  Muon weight decay of the QAT phase (rx7r hard-codes 0.1). Same patch as slot 46's rx7r_wd.py:
                     FastMuon.step sets group["weight_decay"] for every group before each update (a carried or
                     resumed optimizer state would otherwise restore 0.1). AdamW groups (wd 0.01) are not touched.
  cfg["hp_pqn73"]    {"mode": "qn"|"pqn"|"none", "p0": P0, "f1": F1, "amp": AMP}: slot 73's rx7r_pqn.py
                     (Quant-Noise: a share 1-p of the rows of every per-row int4 weight quantizer is not hard-rounded
                     in the training forward; p ramps P0 -> 1 at update fraction F1, plain STE QAT afterwards).
                     Passed to rx7r_pqn.py through its PQN73_* environment variables.

Without either key this is rx7r.py exactly (rx7r_pqn.py with mode none does not wrap anything). Run from
$HP_T3/tree through trun.sh like rx7r.py.
"""
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.join(os.environ["HP_T3"], "tree")
sys.path.insert(0, TREE)
cfg = json.load(open(sys.argv[1]))
RANK0 = int(os.environ.get("RANK", "0")) == 0

pq = cfg.get("hp_pqn73") or {"mode": "none"}
os.environ["PQN73_MODE"] = str(pq.get("mode", "none"))
for k in ("p0", "f1", "amp"):
    if k in pq:
        os.environ["PQN73_" + k.upper()] = repr(float(pq[k]))
if RANK0:
    print("rx7r_b80: pqn73 %s, muon wd %s" % (json.dumps(pq), cfg.get("hp_muon_wd", "rx7r default 0.1")), flush=True)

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
        if not _said[0] and RANK0:
            print("rx7r_b80: Muon weight_decay forced to %g in %d param groups" % (float(wd), len(self.param_groups)), flush=True)
            _said[0] = True
        return _orig(self, closure)

    fastmuon.FastMuon.step = step

sys.argv = [os.path.join(HERE, "rx7r_pqn.py")] + sys.argv[1:]
runpy.run_path(os.path.join(HERE, "rx7r_pqn.py"), run_name="__main__")
