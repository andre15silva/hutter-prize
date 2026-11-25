#!/usr/bin/env python3
"""grad48.py <cfg.json>: slot 48 step 3. Exact gradient of the summed package loss (nats) with respect to the
deployed int4 weights (q * bf16 step) of p2l2x20, over the WHOLE package (torchrun, any number of GPUs).

The weights are set to their dequantised values and the weight quantizers are bypassed (activation quantizers stay on,
as in the strict evaluation), so the gradient is taken at exactly the deployed point.  Two sums are kept:
  g_all : all micro-batch groups                  (defines the code distribution r)
  g_k   : groups with index % eval_stride_k == 0  (the slice a stride-k qeval48 evaluation scores; predictions for that
          measurement use this gradient, so predicted and measured loss refer to the same tokens)
Output <out>/grad.pt: {"g_all": {param: float32}, "g_k": {...}, "q": {...int8}, "s": {...}, "loss_all", "n_all",
"loss_k", "n_k", "k"} plus a check of the bypass on the first group.
cfg keys: base_init, mixed, out, slice_stride (k), overrides (with gradient_checkpointing true), model keys as qeval.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
import types

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3a  # noqa: E402

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from tft import runner as tftrun  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from qeval_lib import weight_quantizers, identity_forward  # noqa: E402


def main():
    cfgj = json.load(open(sys.argv[1]))
    dist.init_process_group(backend="nccl")
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    main_p = rank == 0
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    out = cfgj["out"]
    os.makedirs(out, exist_ok=True)
    raw, cfg = rx3a.build_model(cfgj, "fp32", device, main_p)
    sd = torch.load(cfgj["base_init"], map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.endswith(".qrow")}
    raw.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=True)
    rx3a.install_mixed(raw, cfgj["mixed"], main_p)
    wqs = weight_quantizers(raw)

    data = tftrun.make_data_loader(1, device, rank, world)
    groups = list(data._iter_micro_batch_articles(range(data.n_articles), drop_last=False))
    K = int(cfgj.get("slice_stride", 4))

    # deployed codes and steps
    info = {}
    with torch.no_grad():
        for n, m, w in wqs:
            qi = m(w, initialize_scales_steps=None, return_ints=True)
            deq = m(w, initialize_scales_steps=None, return_ints=False)
            info[n] = (qi.view(w.shape).to(torch.int8).cpu(), deq.detach().clone())

    def loss_of(arts):
        mb = data._make_micro_batch(arts)
        loss = raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                   output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                   override_window_size=None)
        return loss, mb.loss_mask.sum()

    raw.eval()
    with torch.no_grad():
        l_q, _ = loss_of(groups[rank % len(groups)])
    # bypass the weight quantizers at the dequantised weights
    for p in raw.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        for n, m, w in wqs:
            w.copy_(info[n][1].view_as(w))
            m.forward = types.MethodType(identity_forward, m)
    with torch.no_grad():
        l_b, _ = loss_of(groups[rank % len(groups)])
    print("rank %d check: loss quantised %.6f bypassed %.6f diff %.3e" % (rank, l_q.item(), l_b.item(),
                                                                          (l_b - l_q).item()), flush=True)
    assert abs((l_b - l_q).item()) <= 1e-4 * abs(l_q.item()) + 1e-3, "bypass changes the loss"
    for n, m, w in wqs:
        w.requires_grad_(True)
        w.grad = None

    g_k = {n: torch.zeros_like(w, dtype=torch.float64) for n, m, w in wqs}
    g_all = {n: torch.zeros_like(w, dtype=torch.float64) for n, m, w in wqs}
    tot = torch.zeros(4, dtype=torch.float64, device=device)   # loss_all, n_all, loss_k, n_k
    t0 = time.time()
    raw.train()   # dropout is 0.0; train mode only enables arch.py's sub-layer activation checkpointing
    mine = list(range(rank, len(groups), world))
    for j, gi in enumerate(mine):
        for n, m, w in wqs:
            w.grad = None
        loss, nt = loss_of(groups[gi])
        if j == 0:
            print("rank %d first group with grad: %.6f (bypassed eval %.6f)" % (rank, loss.item(), l_b.item()), flush=True)
            assert abs(loss.item() - l_b.item()) <= 1e-4 * abs(l_b.item()) + 1e-3, "train-mode loss differs"
        loss.backward()
        with torch.no_grad():
            for n, m, w in wqs:
                g = w.grad.double()
                g_all[n] += g
                if gi % K == 0:
                    g_k[n] += g
            tot[0] += loss.detach().double()
            tot[1] += nt.double()
            if gi % K == 0:
                tot[2] += loss.detach().double()
                tot[3] += nt.double()
        if main_p and (j % 50 == 0 or j == len(mine) - 1):
            print("group %d/%d  %.0f s  running bits/tok %.6f" % (j + 1, len(mine), time.time() - t0,
                                                                   (tot[0] / tot[1]).item() / math.log(2)), flush=True)
    for d in (g_all, g_k):
        for n in d:
            dist.all_reduce(d[n])
    dist.all_reduce(tot)
    if main_p:
        names = {n: n[: -len(".quantize_weight")] for n, _, _ in wqs}
        res = {"g_all": {names[n]: g_all[n].float().cpu() for n in g_all},
               "g_k": {names[n]: g_k[n].float().cpu() for n in g_k},
               "q": {names[n]: info[n][0] for n in info},
               "deq": {names[n]: info[n][1].float().cpu() for n in info},
               "loss_all": tot[0].item(), "n_all": tot[1].item(), "loss_k": tot[2].item(), "n_k": tot[3].item(),
               "k": K, "n_groups": len(groups)}
        torch.save(res, os.path.join(out, "grad.pt"))
        print("DONE bits/tok all %.7f (n %d)  slice k=%d %.7f (n %d)  %.0f s" % (
            res["loss_all"] / res["n_all"] / math.log(2), res["n_all"], K, res["loss_k"] / res["n_k"] / math.log(2),
            res["n_k"], time.time() - t0), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
