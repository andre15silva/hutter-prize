#!/usr/bin/env python3
"""tie33.py: slot 08's weight tying (tie08.py, copied from exp/08-int-kernel@171d0d1) at ladder-rung widths.

tie08 ties every 2-D block tensor with >= 4096 elements. At rung widths some of those matrices fall below 4096
(e.g. 60 x 60 query projections), so here the tied set is the FULL model's set, by name (tied_names_full.json:
every 2-D block matrix except the KDA beta projection), whatever the width.

    tie33.py init    <parent.tch> <out.tch> [--layout T2]       slot 08's averaged start (MLP units aligned, then
                                                                 averaged, per-row norms kept) from a trained parent
    tie33.py scratch <cfg.json> <out.tch> [--layout T2] [--seed S]   a from-scratch init: the model of cfg.json with
                                                                 its own random init, partner tensors = anchor's
As a trainer wrapper: see rx7q_tie33.py (TIE08_LAYOUT=T2).
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tie08  # noqa: E402

TIED = set(json.load(open(os.path.join(HERE, "tied_names_full.json"))))


def is_tied_name(sub, numel, ndim, layout):
    if ndim != 2 or sub not in TIED:
        return False
    if layout == "T2M":
        return sub.startswith("mlp.")
    return True


tie08.is_tied_name = is_tied_name


def cmd_scratch(a):
    sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
    os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
    import torch
    import rx3
    import arch
    torch.manual_seed(a.seed * 1000)       # rx3/rx7q seed the model init with seed*1000 + rank
    c = json.load(open(a.cfg))
    raw, cfg = rx3.build_model(c, c.get("phase", "bf16"), torch.device("cpu"), False)
    arch.install(raw, cfg, c.get("arch"), False)
    sd = {k: v.clone() for k, v in raw.state_dict().items()}
    n = 0
    for anc, par in tie08.pairs(a.layout):
        for k in list(sd):
            pre = "blocks.%d." % anc
            if not k.startswith(pre):
                continue
            sub = k[len(pre):]
            kp = "blocks.%d.%s" % (par, sub)
            if is_tied_name(sub, sd[k].numel(), sd[k].dim(), a.layout) and kp in sd and sd[kp].shape == sd[k].shape:
                sd[kp] = sd[k].clone()
                n += 1
    torch.save(sd, a.out)
    json.dump({"layout": a.layout, "cfg": a.cfg, "seed": a.seed, "tensors_copied": n}, open(a.out + ".json", "w"))
    print("scratch tied init: %d partner tensors set to the anchor's -> %s" % (n, a.out))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("init")
    i.add_argument("warm")
    i.add_argument("out")
    i.add_argument("--layout", default="T2")
    s = sp.add_parser("scratch")
    s.add_argument("cfg")
    s.add_argument("out")
    s.add_argument("--layout", default="T2")
    s.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "init":
        tie08.cmd_sim_init(a, True)
    else:
        cmd_scratch(a)


if __name__ == "__main__":
    main()
