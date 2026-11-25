#!/usr/bin/env python3
"""cap2rec.py <capture.npz> <strict.tch> <out.rec> <out.params>: convert a slot-07 dyneval capture (frozen model,
stream order; see exp/07-dyneval harness/gpu/dyneval/dyneval.py run_capture) into the 2048-byte row records of the
slot-47 FW47 dump, which harness/fwhead/fwrep.cpp replays, and write the head constants of the state as a params file
(the dump header layout). pfw_y is 0 (no engine value); pmain_y = exp(lpy) of the GPU strict path. The top-32 codes
are re-ordered by ascending index (the engine's order); padding entries (code 0) are dropped."""
import sys

import numpy as np
import torch

V, D, K, TOPK, REC = 208, 192, 4, 32, 2048


def params(sd, path):
    U = sd["unembedding.weight"].float().numpy().astype(np.float32)
    assert U.shape == (V, D)
    s_un = float(sd["unembedding.quantize_activation.scale"].float().reshape(-1)[0])
    plm = sd["logit_mixing_head.weight"].float().numpy().reshape(-1).astype(np.float32)
    s_dn = [float(sd["blocks.%d.mlp.down.quantize_activation.scale" % l].float().reshape(-1)[0]) for l in (12, 13, 14, 15)]
    with open(path, "wb") as f:
        f.write(np.array([0x34375746, V, D, K], np.uint32).tobytes())
        f.write(np.array([s_un] + s_dn, np.float32).tobytes())
        f.write(plm.tobytes())
        f.write(U.tobytes())


def main():
    cap, state, out, outp = sys.argv[1:5]
    sd = torch.load(state, map_location="cpu", weights_only=True)
    params(sd, outp)
    z = np.load(cap)
    n = len(z["y"])
    rec = np.zeros((n, REC), np.uint8)
    rec[:, 4] = z["y"]
    idx = z["idx"].astype(np.int32)        # n, 4, 32
    code = z["code"].astype(np.int32)
    key = np.where(code > 0, idx, 1 << 20)  # padding last, ascending index otherwise
    order = np.argsort(key, axis=2, kind="stable")
    idx = np.take_along_axis(idx, order, 2)
    code = np.take_along_axis(code, order, 2)
    nnz = (code > 0).sum(2)
    idx = np.where(code > 0, idx, 0)
    rec[:, 5:9] = nnz.astype(np.uint8)
    rec[:, 16:20] = np.exp(z["lpy"].astype(np.float64)).astype(np.float32).view(np.uint8).reshape(n, 4)
    o = 20
    rec[:, o:o + 4 * D] = z["x"].astype(np.float32).view(np.uint8).reshape(n, 4 * D)
    o += 4 * D
    rec[:, o:o + 4 * V] = z["prior"].astype(np.float32).view(np.uint8).reshape(n, 4 * V)
    o += 4 * V
    rec[:, o:o + 2 * K * TOPK] = idx.astype(np.uint16).view(np.uint8).reshape(n, 2 * K * TOPK)
    o += 2 * K * TOPK
    rec[:, o:o + K * TOPK] = code.astype(np.uint8).reshape(n, K * TOPK)
    rec.tofile(out)
    np.save(out + ".doc.npy", z["doc"])
    print(n, "rows; mean nnz per block", nnz.mean(0))


if __name__ == "__main__":
    main()
