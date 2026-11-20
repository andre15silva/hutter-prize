#!/usr/bin/env python3
"""Slot 18 analysis: zero-shot whole-row skip. skip_mix.py base.dump skip.dump [label]
Both dumps: per scored row 12 B (f32 p_tf, f32 p_prior, u8 flag, u8 mc, u8 hit, u8 pq), same rows in the same order.
Proxy for the coder's mixture: static linear mix of {tf, PPMd prior, match one-hot}, weights fitted per match-class
bucket on the evaluated rows (in-sample, both arms fitted the same way). Flagged rows in the skip arm have no tf.
Prints bits on flagged / unflagged rows for base and skip, the net delta in bits/token over all scored rows."""
import sys
import numpy as np
DT = np.dtype([("ptf", "<f4"), ("ppr", "<f4"), ("flag", "u1"), ("mc", "u1"), ("hit", "u1"), ("pq", "u1")])
EPS = 3e-8
WT = np.concatenate([[0.0], np.linspace(0.05, 0.95, 19), 1 - np.logspace(-1.3, -4, 12)])
WM = np.concatenate([[0.0], np.logspace(-4, -0.3, 20)])
BUCK = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 14), (15, 15)]

def mixbits(ptf, ppr, hit, mc, use_tf):
    tot = 0.0
    for lo, hi in BUCK:
        m = (mc >= lo) & (mc <= hi)
        if not m.any():
            continue
        t, p, h = ptf[m].astype(np.float64), ppr[m].astype(np.float64), hit[m].astype(np.float64)
        best = np.inf
        for wm in WM:
            for wt in (WT if use_tf else [0.0]):
                if wt + wm >= 1:
                    continue
                q = wt * (t if use_tf else 0) + wm * h + (1 - wt - wm) * p
                b = -np.log2(np.maximum(q, EPS)).sum()
                best = min(best, b)
        tot += best
    return tot

def main():
    a = np.fromfile(sys.argv[1], dtype=DT); b = np.fromfile(sys.argv[2], dtype=DT)
    lab = sys.argv[3] if len(sys.argv) > 3 else ""
    assert len(a) == len(b) and np.array_equal(a["ppr"], b["ppr"]), "dumps do not align"
    fl = b["flag"].astype(bool); n = len(a)
    assert np.isnan(b["ptf"][fl]).all()
    out = {}
    tfa = -np.log2(np.maximum(a["ptf"].astype(np.float64), EPS))
    tfb = -np.log2(np.maximum(np.nan_to_num(b["ptf"]).astype(np.float64), EPS))
    out["tf_base_F"] = tfa[fl].sum(); out["tf_base_U"] = tfa[~fl].sum(); out["tf_skip_U"] = tfb[~fl].sum()
    out["prior_F"] = -np.log2(np.maximum(a["ppr"][fl].astype(np.float64), EPS)).sum()
    out["mix_base_F"] = mixbits(a["ptf"][fl], a["ppr"][fl], a["hit"][fl], a["mc"][fl], True)
    out["mix_skip_F"] = mixbits(a["ptf"][fl], a["ppr"][fl], a["hit"][fl], a["mc"][fl], False)
    out["mix_base_U"] = mixbits(a["ptf"][~fl], a["ppr"][~fl], a["hit"][~fl], a["mc"][~fl], True)
    out["mix_skip_U"] = mixbits(b["ptf"][~fl], b["ppr"][~fl], b["hit"][~fl], b["mc"][~fl], True)
    dF = out["mix_skip_F"] - out["mix_base_F"]; dU = out["mix_skip_U"] - out["mix_base_U"]
    dtfU = out["tf_skip_U"] - out["tf_base_U"]
    print("SKIPMIX %s scored=%d flagged=%d frac=%.4f | tf_bits/row flagged %.4f | mix F base %.4f skip %.4f (prior-only %.4f)"
          " | tf-alone U damage %+.5f b/row(U) | mix U damage %+.5f b/row(U) | net dF %+.5f dU %+.5f total %+.5f bits/scored-row"
          % (lab, n, fl.sum(), fl.mean(), out["tf_base_F"] / max(1, fl.sum()), out["mix_base_F"] / max(1, fl.sum()),
             out["mix_skip_F"] / max(1, fl.sum()), out["prior_F"] / max(1, fl.sum()), dtfU / max(1, (~fl).sum()),
             dU / max(1, (~fl).sum()), dF / n, dU / n, (dF + dU) / n))

if __name__ == "__main__":
    main()
