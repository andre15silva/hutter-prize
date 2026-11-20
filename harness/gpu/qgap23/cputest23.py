#!/usr/bin/env python3
"""cputest23.py: CPU check of qptq23.py's quantisers (no model eval): for the parent's quantised tensors (names from
strict.tch), rate (bits/w incl. 16 b/row scale) and Fisher-weighted / plain MSE for urow, d4row, e8row at a sweep of m.
Uses slot 04's cached Fisher. Also prints the code range per scheme (deployability check)."""
import ast, math, os, sys, json
import numpy as np, torch
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "qptq23.py")).read()
tree = ast.parse(src)
keep = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.Assign)) and getattr(n, "name", "") in
        ("H0", "mse_step", "grid_quant", "_dbox", "_e8box", "_lat_bits", "lattice_quant") or
        (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "SPARSE23" for t in n.targets))]
ns = {"np": np, "torch": torch, "math": math}
exec(compile(ast.Module(body=keep, type_ignores=[]), "qptq23", "exec"), ns)
W = "/proj/assert-berzelius/users/x_andaf/hutter-prize-work"
sd = torch.load(f"{W}/runs/l0-train-a/recovery/ende/model.tch", map_location="cpu", weights_only=True)
ref = torch.load(f"{W}/train/state/neif2-shipped/strict.tch", map_location="cpu", weights_only=True)
F = torch.load(f"{W}/runs/04-qgap/c40-ptq-a/fisher.pt", map_location="cpu")
names = sorted(k[: -len(".quantize_weight.scale")] + ".weight" for k in ref if k.endswith(".quantize_weight.scale"))
names = [n for n in names if n in sd]
nW = sum(sd[n].numel() for n in names); nR = sum(sd[n].shape[0] for n in names)
print(len(names), "tensors", nW, "weights", nR, "rows")
smse = {n: ns["mse_step"](sd[n].float()) for n in names}
for scheme in ("urow", "d4row", "e8row"):
    for m in (1.0, 1.25, 1.5, 1.8, 2.2):
        bits, fe, se, mx = 16.0 * nR, 0.0, 0.0, 0
        for n in names:
            w = sd[n].float()
            if scheme == "urow":
                deq, sym = ns["grid_quant"](w, smse[n] * m, 7)
                bits += sym.numel() * ns["H0"](sym); mx = max(mx, int(sym.abs().max()))
            else:
                deq, b = ns["lattice_quant"](w, smse[n] * m, "d4" if scheme == "d4row" else "e8", n, 10)
                bits += b
            e = (deq - w).square()
            fe += float((e * F[n].float()).sum()); se += float(e.sum())
        print(json.dumps(dict(scheme=scheme, m=m, bits_per_w=round(bits / nW, 4), code_MB=round(bits / 8e6, 4),
                              fisher_err=fe, mse=se / nW)), flush=True)
