#!/usr/bin/env python3
"""e8_clamped.py <model.tch> <out.json>: slot 23. E8 in the integer form 2E8 with |y| <= Y (dense int8 arenas with
d_in <= 192: 6 maddubs chunks in int16 allow |w| <= 10), vs scalar Z7. Weight = s*y/2. Valid in-box point: best of
the even coset (2*D8 point in box) and the odd coset (2*(D8+1/2) point in box), both from the box-constrained D_n
quantiser of lattice_rd_clamped.py. Points saved for Pareto comparison (pareto_summary.py-style)."""
import json, sys
import numpy as np, torch
sys.path.insert(0, ".")
from lattice_rd import code_bits
from lattice_rd_clamped import q_D4 as q_Dbox, q_Z

SPARSE = ("mlp.down", "prior_embedding")

def q_E8box(x, Y):
    # even coset: y = 2d, d in D8, |2d| <= Y  -> d in [-(Y//2), Y//2]
    he = Y // 2
    a = 2 * q_Dbox(x, -he, he)
    # odd coset: y = 2d+1, d in D8, -Y <= 2d+1 <= Y -> d in [ceil((-Y-1)/2), floor((Y-1)/2)]
    lo, hi = int(np.ceil((-Y - 1) / 2)), (Y - 1) // 2
    b = 2 * q_Dbox(x - 0.5, lo, hi) + 1
    da = ((2 * x - a) ** 2).sum(1); db = ((2 * x - b) ** 2).sum(1)
    return np.where((da <= db)[:, None], a, b)

def run_e8(xn8, d, Y):
    x = xn8 / d
    y = q_E8box(x, Y)
    bits = code_bits(y.astype(np.int64), "E8")
    return float(((x - y / 2) ** 2).mean() * d * d), float(bits / xn8.size)

def run_z(xn, d):
    y = xn / d
    q = q_Z(y, -7, 7)
    return float(((y - q) ** 2).mean() * d * d), float(code_bits(q.astype(np.int64), "Z") / xn.size)

def main():
    sd = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    Ys = [int(v) for v in sys.argv[3].split(",")] if len(sys.argv) > 3 else [10, 12, 14]
    recs = []
    for name, w in sd.items():
        if not hasattr(w, "dim") or w.dim() != 2 or w.numel() < 4096 or w.shape[1] % 8:
            continue
        if any(k in name for k in SPARSE):
            continue
        a = w.float().numpy().astype(np.float64)
        xn = a / (np.sqrt((a ** 2).mean(1, keepdims=True)) + 1e-12)
        ds = np.exp(np.linspace(np.log(0.05), np.log(1.5), 36))
        pts = {"Z7": [run_z(xn.reshape(-1, 1), d) for d in ds]}
        for Y in Ys:
            pts[f"E8_{Y}"] = [run_e8(xn.reshape(-1, 8), d, Y) for d in ds]
        recs.append({"name": name, "n": int(a.size), "cls": "dense", "pts": pts})
        print(name, flush=True)
    json.dump({"tensors": recs}, open(sys.argv[2], "w"))

if __name__ == "__main__":
    main()
