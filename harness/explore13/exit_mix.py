#!/usr/bin/env python3
"""Mixer proxy for slot 13's early-exit probe: given per-flagged-row (p_tf, p_prior) dumps of a baseline run and of
an exit run (same rows), report bits of tf alone, prior alone, and the best static linear mix w*tf+(1-w)*prior
(w on a grid), in total bits over the flagged rows.   exit_mix.py base.f32 exit.f32 [...]"""
import sys
import numpy as np
W = np.concatenate([np.linspace(0, 0.9, 91), 1 - np.logspace(-1, -4, 31)])
def stats(path):
    a = np.fromfile(path, dtype=np.float32).reshape(-1, 2).astype(np.float64)
    tf = np.maximum(a[:, 0], 3e-8); pr = np.maximum(a[:, 1], 3e-8)
    mix = [(-np.log2(w * tf + (1 - w) * pr)).sum() for w in W]
    k = int(np.argmin(mix))
    return len(a), -np.log2(tf).sum(), -np.log2(pr).sum(), mix[k], W[k]
for p in sys.argv[1:]:
    n, t, r, m, w = stats(p)
    print("%s rows=%d tf_bits=%.1f prior_bits=%.1f bestmix_bits=%.1f w=%.4f" % (p, n, t, r, m, w))
