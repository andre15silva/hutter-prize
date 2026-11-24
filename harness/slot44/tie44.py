#!/usr/bin/env python3
"""tie44.py: layout T2K for slot 08/33's tying code: only the KDA projections and gates of layers l <-> l+8 are
tied (l in 0,1,2,4,5,6: q/k/v/o projections, forget-gate and output-gate down/up). The MLPs, the softmax-attention
layers (3/11, 7/15), short convolutions, beta, decay, dt_bias and AttnRes queries stay per layer.

    tie44.py init <parent.tch> <out.tch>     aligned-average start (slot 08's rule, tie33's tied-name set, T2K pairs)
    tie44.py count <state.tch>               parameters removed by T2K
As a module (import tie44 first): tie44.tie08.tie_parameters(raw, "T2K").
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.join(os.path.dirname(HERE), "slot33")):
    if p not in sys.path:
        sys.path.insert(0, p)
import tie33  # noqa: E402  (patches tie08.is_tied_name with the full model's tied-name set)
import tie08  # noqa: E402

_pairs0 = tie08.pairs
_is0 = tie08.is_tied_name
KDA_PAIRS = [(l, l + 8) for l in range(8) if l % 4 != 3]


def pairs(layout):
    if layout == "T2K":
        return list(KDA_PAIRS)
    return _pairs0(layout)


def is_tied_name(sub, numel, ndim, layout):
    if layout == "T2K":
        return ndim == 2 and sub in tie33.TIED and sub.startswith("attention.")
    return _is0(sub, numel, ndim, layout)


tie08.pairs = pairs
tie08.is_tied_name = is_tied_name


def tied_keys(sd):
    out = []
    for a, b in KDA_PAIRS:
        for k, v in sd.items():
            pre = "blocks.%d." % b
            if k.startswith(pre) and is_tied_name(k[len(pre):], v.numel(), v.dim(), "T2K"):
                out.append(k)
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    i = sp.add_parser("init")
    i.add_argument("warm")
    i.add_argument("out")
    c = sp.add_parser("count")
    c.add_argument("state")
    a = ap.parse_args()
    if a.cmd == "init":
        a.layout = "T2K"
        tie08.cmd_sim_init(a, True)
    else:
        import torch
        sd = torch.load(a.state, map_location="cpu", weights_only=True)
        ks = tied_keys(sd)
        print(json.dumps({"partner_tensors": ks, "params_removed": int(sum(sd[k].numel() for k in ks)),
                          "params_total": int(sum(v.numel() for v in sd.values()))}, indent=1))


if __name__ == "__main__":
    main()
