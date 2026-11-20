#!/usr/bin/env python3
"""bake_lat.py <model.tch in> <model.tch out> <codes.json> (slot 23): replace every quantised weight by its D4-lattice
reconstruction s*z (so the strict scalar evaluation reproduces z exactly) and write per-tensor code statistics:
scalar order-0 bits of the codes and the D4 code bits (last coordinate given the group parity); the difference is what
a parity-aware container saves over the scalar pooled estimate of qeval.py."""
import json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lattice_fq as L

sd = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
lo, hi = float(os.environ.get("LAT23_LO", "-7")), float(os.environ.get("LAT23_HI", "7"))
new, codes = L.bake_state_dict(sd, lo, hi)
torch.save(new, sys.argv[2])
rec = {"tensors": {}, "n": 0, "scalar_bits": 0.0, "d4_bits": 0.0, "parity_violations": 0}
for k, z in codes.items():
    sb, db = L.scalar_code_bits(z), L.d4_code_bits(z)
    rec["parity_violations"] += int(((z.reshape(-1, 4).sum(1) % 2) != 0).sum())
    rec["tensors"][k] = {"n": z.numel(), "scalar_bits": sb, "d4_bits": db, "max_abs": int(z.abs().max())}
    rec["n"] += z.numel(); rec["scalar_bits"] += sb; rec["d4_bits"] += db
rec["saved_B"] = (rec["scalar_bits"] - rec["d4_bits"]) / 8
rec["saved_bits_per_w"] = (rec["scalar_bits"] - rec["d4_bits"]) / max(rec["n"], 1)
json.dump(rec, open(sys.argv[3], "w"), indent=1)
print("bake: %d tensors, %d weights, parity saving %.0f B (%.4f bit/w), violations %d" % (
    len(codes), rec["n"], rec["saved_B"], rec["saved_bits_per_w"], rec["parity_violations"]))
