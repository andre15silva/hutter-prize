#!/usr/bin/env python3
"""steer_mid.py <cfg.json>  (slot 17; GPU, torchrun 1 rank; same model/package setup as slot 07's dyneval.py)

Oracle per-document steering INSIDE the frozen shipped transformer. For every document of a slice (one document per
micro-batch, no cross-document state, as in the coder): find the vector z (R^192) that, added to the output of
sublayer `site` (default: the MLP down-projection of block L) at every row of the document, minimises the document's
own loss (the encoder knows the document). Then, cross-fitted (basis from even docs, evaluated on odd docs): the
global mean of z (free: ships once), and rank-r per-document coefficients as a two-part code (quantised with step
delta x per-dim std, cost = empirical entropy pooled over the odd docs). Net = gain - cost, in bits.
Noise floor: fitting k free parameters to a document gains ~k/2 nats in-sample even without signal; the two-part
code accounts for that.

cfg keys (besides the rx3a ones written by mkcfg.py): out, init, slices [{name,row_start,rows}], layers [ints],
iters (LBFGS iterations, default 25), ranks, deltas, max_doc_rows (longer docs skipped, default 65536).
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3a  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from tft import runner as tftrun  # noqa: E402

LN2 = math.log(2.0)


def doc_batches(data, row_start, rows, max_rows):
    from pysrc.data import MicroBatch
    dr = data._doc_rows
    d = int(np.searchsorted(dr, row_start, side="left"))
    out, total = [], 0
    keep = data.micro_batch_tokens
    while total < rows and d < len(dr) - 1:
        L = int(dr[d + 1] - dr[d])
        total += L
        if L <= max_rows:
            size = max(256, 1 << (L - 1).bit_length())
            object.__setattr__(data, "micro_batch_tokens", size)
            mb = data._make_micro_batch([d])
            out.append((d, MicroBatch(*(t.cpu() for t in (mb.input_tokens, mb.output_tokens, mb.loss_mask, mb.priors,
                                                            mb.cumulative_sequence_lengths)))))
        d += 1
    object.__setattr__(data, "micro_batch_tokens", keep)
    return out


def to_dev(mb, dev):
    from pysrc.data import MicroBatch
    return MicroBatch(*(t.to(dev) for t in (mb.input_tokens, mb.output_tokens, mb.loss_mask, mb.priors,
                                            mb.cumulative_sequence_lengths)))


class Steer:
    def __init__(self, mod):
        self.v = None
        self.h = mod.register_forward_hook(self.hook)

    def hook(self, m, args, out):
        return out if self.v is None else out + self.v.to(out.dtype)


def nll(raw, mb):
    lg = raw.compute_logits(input_tokens=mb.input_tokens, priors=mb.priors,
                            cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
    l = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), mb.output_tokens.flatten(), reduction="none")
    return torch.where(mb.loss_mask.flatten(), l, torch.zeros_like(l)).sum()


def fit(raw, st, mb, iters, basis=None, off=None):
    r = 192 if basis is None else basis.shape[1]
    th = torch.zeros(r, device=mb.input_tokens.device, requires_grad=True)

    def full(t):
        f = t if basis is None else basis @ t
        return f if off is None else f + off
    opt = torch.optim.LBFGS([th], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe", history_size=10)

    def closure():
        opt.zero_grad()
        st.v = full(th)
        l = nll(raw, mb)
        l.backward()
        return l
    opt.step(closure)
    with torch.no_grad():
        st.v = full(th)
        l = float(nll(raw, mb))
    st.v = None
    return th.detach(), l


def evaluate(raw, st, mb, v):
    with torch.no_grad():
        st.v = v
        l = float(nll(raw, mb))
        st.v = None
    return l


def main():
    cfgj = json.load(open(sys.argv[1]))
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(0)
    dev = torch.device("cuda", 0)
    out = cfgj["out"]
    os.makedirs(out, exist_ok=True)
    raw, cfg = rx3a.build_model(cfgj, "fp32", dev, True)
    sd = torch.load(cfgj["init"], map_location=dev, weights_only=True)
    raw.load_state_dict({k: v for k, v in sd.items() if not k.endswith(".qrow")}, strict=True)
    for p in raw.parameters():
        p.requires_grad_(False)
    raw.eval()   # no activation checkpointing: the steering hook must see gradients (docs <= max_doc_rows)
    assert cfg.dropout == 0.0
    data = tftrun.make_data_loader(1, dev, 0, 1)
    iters = int(cfgj.get("iters", 25))
    ranks = cfgj.get("ranks", [1, 2, 4, 8, 16, 32])
    deltas = cfgj.get("deltas", [0.125, 0.25, 0.5, 1.0, 2.0])
    res = json.load(open(os.path.join(out, "steer_mid.json"))) if os.path.exists(os.path.join(out, "steer_mid.json")) else {}
    for sl in cfgj["slices"]:
        docs = doc_batches(data, int(sl["row_start"]), int(sl["rows"]), int(cfgj.get("max_doc_rows", 32768)))
        mbs = [to_dev(mb, dev) for _, mb in docs]
        with torch.no_grad():
            base = np.array([float(nll(raw, mb)) for mb in mbs])
        n_sc = int(sum(int(mb.loss_mask.sum()) for mb in mbs))
        print("SLICE", sl["name"], len(docs), "docs", n_sc, "scored, %.5f bits/token" % (base.sum() / n_sc / LN2), flush=True)
        for L in cfgj.get("layers", [3, 7, 11]):
            key = "%s/L%d" % (sl["name"], L)
            if key in res:
                continue
            t0 = time.time()
            st = Steer(raw.blocks[L].mlp.down)
            Z = np.zeros((len(mbs), 192))
            opt_l = np.zeros(len(mbs))
            for i, mb in enumerate(mbs):
                z, l = fit(raw, st, mb, iters)
                Z[i] = z.cpu().numpy()
                opt_l[i] = l
            ev, od = np.arange(0, len(mbs), 2), np.arange(1, len(mbs), 2)
            mean = torch.from_numpy(Z[ev].mean(0)).float().to(dev)
            base_g = base.copy()
            for i in od:
                base_g[i] = evaluate(raw, st, mbs[i], mean)
            # basis from the UNCENTRED even-doc optima, no offset: rank-r gains are measured against no side info
            # (a global offset would be free, but the mean of per-doc optima is not the best global offset)
            _, _, vt = np.linalg.svd(Z[ev], full_matrices=False)
            r_out = {"docs": len(mbs), "scored": n_sc, "base_bits": float(base.sum() / LN2),
                     "oracle_full_gain_bits": float((base - opt_l).sum() / LN2),
                     "noise_floor_full_bits": len(mbs) * 96 / LN2,
                     "odd_base_bits": float(base[od].sum() / LN2),
                     "global_mean_gain_bits_odd": float((base[od] - base_g[od]).sum() / LN2), "ranks": {}}
            for r in ranks:
                B = torch.from_numpy(vt[:r].T.copy()).float().to(dev)
                C = np.zeros((len(mbs), r))
                for i in od:
                    C[i] = fit(raw, st, mbs[i], iters, basis=B)[0].cpu().numpy()
                c = C[od]
                scale = c.std(0) + 1e-12
                best, rows = None, []
                for dl in deltas:
                    q = np.rint(c / (scale * dl)).astype(np.int64)
                    cost = 0.0
                    for j in range(r):
                        _, cnt = np.unique(q[:, j], return_counts=True)
                        cost += float(-(cnt * np.log2(cnt / cnt.sum())).sum())
                    gain = 0.0
                    for k, i in enumerate(od):
                        v = B @ torch.from_numpy(q[k] * scale * dl).float().to(dev)
                        gain += (base[i] - evaluate(raw, st, mbs[i], v)) / LN2
                    row = {"delta": dl, "gain_bits": gain, "cost_bits": cost, "net_bits": gain - cost}
                    rows.append(row)
                    if best is None or row["net_bits"] > best["net_bits"]:
                        best = row
                r_out["ranks"][str(r)] = {"best": best, "best_net_frac_odd": best["net_bits"] / r_out["odd_base_bits"],
                                          "all": rows}
                print(key, "rank", r, json.dumps(best), flush=True)
            st.h.remove()
            r_out["secs"] = time.time() - t0
            res[key] = r_out
            json.dump(res, open(os.path.join(out, "steer_mid.json"), "w"), indent=1)
            print("RESULT", key, json.dumps({k: v for k, v in r_out.items() if k != "ranks"}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
