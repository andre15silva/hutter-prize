#!/usr/bin/env python3
"""Slot 38: S price and break-even of removable structural units (whole layers, mixers, MLPs, AttnRes pairs, KDA
heads, attention query heads) from the real tensors.

Per-weight code cost: slot 31's exact per-weight bit costs of the p2l2x20 container (`c/<tensor>.q` in
runs/s31/p2l2x20/cost.npz: the adaptive coder's cost of each int4 symbol). Plus 2 B per int4 row (its bf16 scale)
and 2 B per value of every tensor that is not int4-coded (convolutions, dt_bias, decay, beta, norms, AttnRes
queries, value-embedding coefficients: stored as 16-bit floats; an approximation, < 1 % of any unit).
S of a unit = 2 x its container bytes (the container ships twice). Break-even dCE = S / K with
K = 0.765 * 487,298,491 / 8 = 46,597,918 B of S per bit/token (slot 24's pass-through, slot 28's constant).
Also reported at the flat 3.2 bits/weight the task quotes.

    units38.py [--state parent.tch] [--cost cost.npz] [--json out.json]
"""
import argparse
import json
import os

import numpy as np

W = os.environ.get("HP_WORK", "/proj/assert-berzelius/users/x_andaf/hutter-prize-work")
K = 0.765 * 487298491 / 8
NL, KDA_H, DH = 16, 3, 64
ATTN = {3, 7, 11, 15}


def load(state, cost):
    import torch
    sd = torch.load(state, map_location="cpu", weights_only=True)
    shapes = {k: tuple(v.shape) for k, v in sd.items()}
    z = np.load(cost)
    bits = {k[2:-2]: z[k] for k in z.files if k.startswith("c/")}   # "c/<name>.q" -> per-weight bits
    return shapes, bits


class Pricer:
    def __init__(self, shapes, bits):
        self.shapes, self.bits = shapes, bits

    def full(self, name):
        """(bytes at measured cost, bytes at 3.2 bits/weight, params) of a whole tensor"""
        shp = self.shapes[name]
        n = int(np.prod(shp))
        if name in self.bits:
            rows = shp[0]
            return np.nansum(self.bits[name].astype(np.float64)) / 8 + 2 * rows, n * 3.2 / 8 + 2 * rows, n
        return 2.0 * n, 2.0 * n, n

    def rows(self, name, sl):
        shp = self.shapes[name]
        n = (sl.stop - sl.start) * int(np.prod(shp[1:]))
        if name in self.bits:
            r = sl.stop - sl.start
            return np.nansum(self.bits[name][sl].astype(np.float64)) / 8 + 2 * r, n * 3.2 / 8 + 2 * r, n
        return 2.0 * n, 2.0 * n, n

    def cols(self, name, sl):
        """columns of an int4 matrix: the row scales stay"""
        shp = self.shapes[name]
        n = shp[0] * (sl.stop - sl.start)
        if name in self.bits:
            return np.nansum(self.bits[name][:, sl].astype(np.float64)) / 8, n * 3.2 / 8, n
        return 2.0 * n, 2.0 * n, n


def add(*xs):
    return tuple(sum(v) for v in zip(*xs))


def units(P):
    out = {}
    pre = lambda l: "blocks.%d." % l  # noqa: E731

    def tensors(prefix):
        return [k for k in P.shapes if k.startswith(prefix)]

    for l in range(NL):
        mix = add(*[P.full(k) for k in tensors(pre(l) + "attention.")], P.full(pre(l) + "q_mix.w"))
        if l in ATTN:
            mix = add(mix, P.full("value_embeddings.%d.inner.weight" % (l // 4)))
        mlp = add(*[P.full(k) for k in tensors(pre(l) + "mlp.")], P.full(pre(l) + "q_mlp.w"))
        kind = "attn" if l in ATTN else "kda"
        out["mix%d" % l] = (kind + "-mixer",) + mix
        out["mlp%d" % l] = ("mlp",) + mlp
        out["L%d" % l] = (kind + "-layer",) + add(mix, mlp)
        a = pre(l) + "attention."
        for h in range(KDA_H):
            s = slice(h * DH, (h + 1) * DH)
            if l in ATTN:
                u = add(P.rows(a + "query_projection.weight", s), P.cols(a + "output_projection.weight", s))
                out["H%d.%d" % (l, h)] = ("attn-qhead",) + u
            else:
                u = add(*[P.rows(a + n, s) for n in ("query_projection.weight", "key_projection.weight",
                                                      "value_projection.weight", "query_convolution.weight",
                                                      "key_convolution.weight", "value_convolution.weight",
                                                      "forget_gate_projection.down.weight",
                                                      "output_gate_projection.down.weight", "dt_bias")],
                        P.rows(a + "beta_projection.weight", slice(h, h + 1)),
                        P.cols(a + "output_projection.weight", s),
                        P.rows(a + "log_baseline_decay_rate", slice(h, h + 1)))
                out["H%d.%d" % (l, h)] = ("kda-head",) + u
    for p in range(NL // 2):
        out["P%d" % p] = ("pair",) + add(out["L%d" % (2 * p)][1:], out["L%d" % (2 * p + 1)][1:])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default=os.path.join(W, "runs/04-qgap/full/parent2/train/model.tch"))
    ap.add_argument("--cost", default=os.path.join(W, "runs/s31/p2l2x20/cost.npz"))
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    shapes, bits = load(a.state, a.cost)
    P = Pricer(shapes, bits)
    tot = add(*[P.full(k) for k in shapes])
    U = units(P)
    rows = {}
    print("whole model: %d params, %.0f B at measured cost (container 3,483,102 B incl. headers)" % (tot[2], tot[0]))
    print("%-8s %-12s %9s %10s %9s %10s %9s" % ("unit", "kind", "params", "B/copy", "S (KB)", "dCE*", "dCE*@3.2"))
    for k, (kind, b, b32, n) in U.items():
        rows[k] = {"kind": kind, "params": int(n), "bytes_copy": b, "S_B": 2 * b, "be_dce": 2 * b / K,
                   "bytes_copy_3p2": b32, "be_dce_3p2": 2 * b32 / K}
        print("%-8s %-12s %9d %10.0f %9.1f %10.5f %9.5f" % (k, kind, n, b, 2 * b / 1e3, 2 * b / K, 2 * b32 / K))
    if a.json:
        json.dump({"K": K, "total": {"params": tot[2], "bytes": tot[0]}, "units": rows}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
