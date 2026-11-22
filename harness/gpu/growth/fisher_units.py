#!/usr/bin/env python3
"""fisher_units.py <cfg.json>: per-unit saliency and activation density of every MLP, on GPU (torchrun, 1 rank).

cfg keys: init (state .tch, bf16 phase), out (.npz), n_micro (micro-batches, spread evenly over the package),
overrides/arch/ve_sentinel (as the chain configs; d_mlp must match init), act_scales (optional strict .tch whose
blocks.L.mlp.down.quantize_activation.scale gives the int8 step of the down projection's input).

Saliency of unit i of layer L (Fisher / first-order Taylor, Molchanov et al. 2019): s_i = sum_mb (sum_t g_t,i a_t,i)^2
with a = relu(up x)^2 (the unit's activation) and g = dLoss/da. Computed from parameter gradients only:
dL/dW_down[:, i] = sum_t delta_t a_t,i, hence sum_c W_down[c,i] * dL/dW_down[c,i] = sum_t g_t,i a_t,i.
Loss = summed nats of the micro-batch (as the model returns it). Density: fraction of (position, unit) pairs with
a > 0 (relu active) and with a >= 0.5 * int8 step (nonzero int8 code: the work the engine's sparse down
projection does, opt/qmat_sparse.cpp), over scored and unscored rows alike.
Writes <out> (L<l> = saliency, D<l>_relu / D<l>_q = per-unit density) and <out>.json (per-layer summary).
"""
from __future__ import annotations

import json
import os
import sys
import time
import types

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3  # noqa: E402
import arch  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from tft import runner as tftrun  # noqa: E402


def short_groups(data, P, n):
    """n groups of whole documents with at most P positions each: from n evenly spaced starting points of a seed-0
    permutation of the documents, documents are packed greedily until the next one would not fit. Lengths are the
    loader's own (len of data.zeilen(a)[0] for the paket loader: inserted rows included), not _article_starts.
    The loader pads every micro-batch to TFT_MICRO_BATCH_TOKENS and that cannot go below the longest document
    (131,038 rows), so eager forward+backward at 131,072 positions would need the memory of an uncompiled training
    step; short groups avoid that. Documents longer than P are never sampled (noted in the summary)."""
    order = np.random.default_rng(0).permutation(data.n_articles)
    zl = getattr(data, "zeilen", None)

    def length(a):
        if zl is not None:
            return len(zl(int(a))[0])
        st = data._article_starts
        return int(st[a + 1] - st[a] - 1)

    groups = []
    for s0 in np.linspace(0, len(order) - 1, n).round().astype(int):
        cur, used, k = [], 0, int(s0)
        while k < len(order) and len(cur) < 512:
            L = length(order[k])
            k += 1
            if L <= 0 or L > P:
                continue
            if used + L > P:
                break
            cur.append(int(order[k - 1]))
            used += L
        if cur:
            groups.append(cur)
    return groups


def shorten(mb, P):
    """the first P positions of a padded micro-batch whose documents end at or before P"""
    cu = [int(x) for x in mb.cumulative_sequence_lengths[0].tolist()]
    cu = [x for x in cu if x < P] + [P]
    return types.SimpleNamespace(
        input_tokens=mb.input_tokens[:, :P].contiguous(), output_tokens=mb.output_tokens[:, :P].contiguous(),
        loss_mask=mb.loss_mask[:, :P].contiguous(), priors=mb.priors[:, :P].contiguous(),
        cumulative_sequence_lengths=torch.tensor([cu], dtype=torch.int32, device=mb.input_tokens.device))


def main():
    cfgj = json.load(open(sys.argv[1]))
    dist.init_process_group(backend="nccl")
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    assert world == 1, "run with one rank"
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    torch.manual_seed(1)
    raw, cfg = rx3.build_model(cfgj, "bf16", dev, True)
    arch.install(raw, cfg, cfgj.get("arch"), True)
    rx3.load_init(raw, cfgj["init"], True, dev, True)
    L = len(raw.blocks)
    d = cfg.d_mlp
    step = {}
    if cfgj.get("act_scales"):
        sd = torch.load(cfgj["act_scales"], map_location="cpu", weights_only=True)
        for l in range(L):
            step[l] = float(sd["blocks.%d.mlp.down.quantize_activation.scale" % l].float().abs().max())
    sal = [torch.zeros(d, dtype=torch.float64, device=dev) for _ in range(L)]
    nz_relu = [torch.zeros(d, dtype=torch.float64, device=dev) for _ in range(L)]
    nz_q = [torch.zeros(d, dtype=torch.float64, device=dev) for _ in range(L)]
    npos = torch.zeros((), dtype=torch.float64, device=dev)

    def hook(l):
        def f(mod, inp):
            a = inp[0].detach()
            a2 = a.reshape(-1, a.shape[-1])
            nz_relu[l].add_((a2 > 0).sum(0).double())
            if l in step:
                nz_q[l].add_((a2.float() >= 0.5 * step[l]).sum(0).double())
            if l == 0:
                npos.add_(a2.shape[0])
        return f

    hs = [raw.blocks[l].mlp.down.register_forward_pre_hook(hook(l)) for l in range(L)]
    data = tftrun.make_data_loader(1, dev, 0, 1)
    P = int(cfgj.get("positions", 32768))
    groups = short_groups(data, P, int(cfgj.get("n_micro", 128)))
    raw.train()
    t0 = time.time()
    loss_sum, tok = 0.0, 0.0
    pick = range(len(groups))
    for gi in pick:
        mb = shorten(data._make_micro_batch(groups[gi]), P)
        raw.zero_grad(set_to_none=True)
        loss = raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                   output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                   override_window_size=None)
        loss.backward()
        loss_sum += float(loss.detach())
        tok += float(mb.loss_mask.sum())
        with torch.no_grad():
            for l in range(L):
                w = raw.blocks[l].mlp.down.weight
                sal[l].add_((w.float() * w.grad.float()).sum(0).double().square())
    for h in hs:
        h.remove()
    out = cfgj["out"]
    arrs = {}
    summ = {"init": cfgj["init"], "d_mlp": d, "n_micro": int(len(pick)), "positions_per_micro": P,
            "positions": float(npos), "bits_per_tok_sampled": loss_sum / max(tok, 1) / np.log(2), "seconds": time.time() - t0,
            "layers": {}}
    for l in range(L):
        s = sal[l].cpu().numpy()
        arrs["L%d" % l] = s
        dr = (nz_relu[l] / npos).cpu().numpy()
        arrs["D%d_relu" % l] = dr
        e = {"density_relu": float(dr.mean()), "saliency_sum": float(s.sum()),
             "frac_saliency_bottom25pct_units": float(np.sort(s)[: d // 4].sum() / max(s.sum(), 1e-300)),
             "dead_units_relu": int((nz_relu[l] == 0).sum())}
        if l in step:
            dq = (nz_q[l] / npos).cpu().numpy()
            arrs["D%d_q" % l] = dq
            e.update(density_int8=float(dq.mean()), int8_step=step[l])
        summ["layers"][str(l)] = e
    summ["density_relu_mean"] = float(np.mean([summ["layers"][str(l)]["density_relu"] for l in range(L)]))
    if step:
        summ["density_int8_mean"] = float(np.mean([summ["layers"][str(l)]["density_int8"] for l in range(L)]))
    np.savez(out, **arrs)
    json.dump(summ, open(out + ".json", "w"), indent=1)
    print("FISHER", json.dumps({k: v for k, v in summ.items() if k != "layers"}), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
