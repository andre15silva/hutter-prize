#!/usr/bin/env python3
"""qarm_util.py: small CPU helpers of qarm.sh (slot 04).

  qarm_util.py mixed <names npz> <qmax> <out.npz>
      a per-row grid file for rx3/rx7r 'mixed': every weight quantizer named in <names npz> (e.g. the shipped
      qrow.npz: 155 quantizers) gets qmax for all its rows (upstream's Fisher allocation at budget 1.00 gave 7 to
      99.75 % of the rows and 1 to the dead ones: practically uniform 7)
  qarm_util.py graft-scales <state dir> <donor state dir | donor .tch> <out json>
      replace every quantizer scale (*.quantize_*.scale) in <state dir>/model.tch by the donor's, keep everything
      else (weights must be equal, the qrow buffers stay the arm's own), and rewrite the sha256 in state.json so the
      rx7r resume accepts it. Used for H1: the wide-grid arm starts with the control's scales (step max|row|/7)
      instead of max|row|/15, so the two arms differ ONLY in the clamp at the start. Also used to start from the shipped
      quantised state (donor = strict.tch: learned weight AND activation scales); donor rows with scale 0 keep the arm's
      own scale, and weight rows that are zero in the donor may differ by the 1e-30 lift.
"""
import hashlib
import json
import os
import sys

import numpy as np
import torch


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def mixed(names, qmax, out):
    z = np.load(names)
    np.savez(out, **{k: np.full(z[k].shape, float(qmax), np.float32) for k in z.files})
    print("mixed: %d quantizers, qmax %d -> %s" % (len(z.files), int(qmax), out))


def graft_scales(sdir, donor, out_json):
    p = os.path.join(sdir, "model.tch")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    dfile = donor if os.path.isfile(donor) else os.path.join(donor, "model.tch")
    dd = torch.load(dfile, map_location="cpu", weights_only=True)
    dd = {k: v for k, v in dd.items() if not k.endswith(".qrow")}
    sk = {k for k in sd if not k.endswith(".qrow")}
    assert sk == set(dd), (sorted(sk ^ set(dd)))[:10]
    n_scale = n_w_equal = n_w = n_keep0 = n_lifted = 0
    rel = []
    for k in sd:
        if k.endswith(".scale") and ".quantize_" in k:
            d, a = dd[k].float(), sd[k].float()
            rel.append(float(((a - d).abs() / d.abs().clamp_min(1e-30)).median()))
            zero = d == 0          # donor row with scale 0 (an all-zero row of the shipped weights): keep the arm's own
            n_keep0 += int(zero.sum())
            sd[k] = torch.where(zero, sd[k], dd[k].to(sd[k].dtype))
            n_scale += 1
        elif k.endswith(".qrow"):
            continue
        else:
            n_w += 1
            if torch.equal(sd[k], dd[k]):
                n_w_equal += 1
            elif sd[k].dim() == 2 and sd[k].is_floating_point():
                # allowed: rows that are all zero in the donor and were lifted to |max| <= 1e-30 (mlp_lift, lift_subnormal)
                diff = (sd[k] != dd[k]).any(1)
                # (rows that are zero or subnormal in the donor -- e.g. NP2 dead-dim marker rows -- and lifted to 1e-30
                # by mlp_lift.py / rx7r's lift_subnormal)
                ok = bool((dd[k][diff].abs().amax(1) < 1e-30).all()) and float(sd[k][diff].abs().amax()) <= 1.01e-30
                assert ok, "weights differ between arm and donor beyond lifted zero rows: " + k
                n_w_equal += 1
                n_lifted += int(diff.sum())
    assert n_w_equal == n_w, "weights differ between arm and donor: %d of %d equal" % (n_w_equal, n_w)
    tmp = p + ".tmp"
    torch.save(sd, tmp)
    os.replace(tmp, p)
    meta = json.load(open(os.path.join(sdir, "state.json")))
    meta["sha256_model.tch"] = sha(p)
    meta["hp_graft_scales_from"] = donor
    json.dump(meta, open(os.path.join(sdir, "state.json"), "w"), indent=1)
    info = {"scales_replaced": n_scale, "zero_scale_rows_kept": n_keep0, "lifted_rows": n_lifted, "other_tensors_equal": n_w_equal, "median_rel_diff_before": float(np.median(rel)),
            "donor": donor, "state": sdir}
    json.dump(info, open(out_json, "w"), indent=1)
    print("graft-scales:", json.dumps(info))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "mixed":
        mixed(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif cmd == "graft-scales":
        graft_scales(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit("unknown command " + cmd)
