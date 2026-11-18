#!/usr/bin/env python3
"""qarm_util.py: small CPU helpers of qarm.sh (slot 04).

  qarm_util.py mixed <names npz> <qmax> <out.npz>
      a per-row grid file for rx3/rx7r 'mixed': every weight quantizer named in <names npz> (e.g. the shipped
      qrow.npz: 155 quantizers) gets qmax for all its rows (upstream's Fisher allocation at budget 1.00 gave 7 to
      99.75 % of the rows and 1 to the dead ones: practically uniform 7)
  qarm_util.py graft-scales <state dir> <donor state dir> <out json>
      replace every quantizer scale (*.quantize_*.scale) in <state dir>/model.tch by the donor's, keep everything
      else (weights must be equal, the qrow buffers stay the arm's own), and rewrite the sha256 in state.json so the
      rx7r resume accepts it. Used for H1: the wide-grid arm starts with the control's scales (step max|row|/7)
      instead of max|row|/15, so the two arms differ ONLY in the clamp at the start.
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
    dd = torch.load(os.path.join(donor, "model.tch"), map_location="cpu", weights_only=True)
    assert set(sd) == set(dd), (sorted(set(sd) ^ set(dd)))[:10]
    n_scale = n_w_equal = n_w = 0
    rel = []
    for k in sd:
        if k.endswith(".scale") and ".quantize_" in k:
            rel.append(float(((sd[k].float() - dd[k].float()).abs() / dd[k].float().abs().clamp_min(1e-30)).median()))
            sd[k] = dd[k].clone()
            n_scale += 1
        elif k.endswith(".qrow"):
            continue
        else:
            n_w += 1
            n_w_equal += int(torch.equal(sd[k], dd[k]))
    assert n_w_equal == n_w, "weights differ between arm and donor: %d of %d equal" % (n_w_equal, n_w)
    tmp = p + ".tmp"
    torch.save(sd, tmp)
    os.replace(tmp, p)
    meta = json.load(open(os.path.join(sdir, "state.json")))
    meta["sha256_model.tch"] = sha(p)
    meta["hp_graft_scales_from"] = donor
    json.dump(meta, open(os.path.join(sdir, "state.json"), "w"), indent=1)
    info = {"scales_replaced": n_scale, "other_tensors_equal": n_w_equal, "median_rel_diff_before": float(np.median(rel)),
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
