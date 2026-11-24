#!/usr/bin/env python3
"""ablate38.py <cfg.json> <specs.txt> <out.jsonl> [--shard i --nshard n] [--stride k]: eval0 ablation map.

One process (torchrun, 1 rank), model built and loaded once (rx3a.build_model / load_init / install_mixed, i.e.
upstream's evaluation of the phase in cfg: bf16, or fp32 = the strict deployed form), then for every spec of this
shard: prune38.set_spec + rx3a.full_eval over every document of the package in $PKG (or every k-th micro-batch
group with --stride). One JSON line per spec. The first spec of shard 0 is also evaluated with the ORIGINAL
arch.py forward ("orig"), so "base" == "orig" checks the patched forward bit for bit.
Specs: one per line (prune38.parse syntax), '#' comments.
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3a  # noqa: E402
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from tft import runner as tftrun  # noqa: E402


@torch.no_grad()
def strided_eval(raw, data, device, stride):
    if stride <= 1:
        return rx3a.full_eval(raw, data, 0, 1, device)
    raw.eval()
    groups = list(data._iter_micro_batch_articles(range(data.n_articles), drop_last=False))
    ls = torch.zeros((), dtype=torch.float64, device=device)
    ts = torch.zeros((), dtype=torch.float64, device=device)
    for gi in range(0, len(groups), stride):
        mb = data._make_micro_batch(groups[gi])
        loss = raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                   output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                   override_window_size=None)
        ls += loss.double()
        ts += mb.loss_mask.sum().double()
    raw.train()
    n = (ls / ts).item()
    return {"nats_per_tok": n, "bits_per_tok": n / math.log(2), "n_scored": int(ts.item())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("specs")
    ap.add_argument("out")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    cfgj = json.load(open(a.cfg))
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    torch.manual_seed(int(cfgj.get("seed", 1)) * 1000)
    phase = cfgj["phase"]
    raw, cfg = rx3a.build_model(cfgj, phase, device, True)
    rx3a.load_init(raw, cfgj["init"], bool(cfgj.get("init_strict", True)), device, True)
    if cfgj.get("mixed") and phase in ("qat", "fp32"):
        rx3a.install_mixed(raw, cfgj["mixed"], True)
    import prune38
    data = tftrun.make_data_loader(1, device, 0, 1)
    specs = [s.split("#")[0].strip() for s in open(a.specs)]
    specs = [s for s in specs if s]
    mine = specs[a.shard::a.nshard]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            try:
                done.add(json.loads(line)["spec"])
            except ValueError:
                pass
    f = open(a.out, "a")

    def rec(spec, r, t0):
        r.update(spec=spec, tag=a.tag, phase=phase, init=cfgj["init"], stride=a.stride, eval_s=time.time() - t0,
                 pkg=os.environ.get("PKG", ""), shard=a.shard)
        f.write(json.dumps(r) + "\n")
        f.flush()
        print("ABL", json.dumps(r), flush=True)

    if a.shard == 0 and "orig" not in done:
        t0 = time.time()
        rec("orig", strided_eval(raw, data, device, a.stride), t0)
    prune38.install(raw, cfg)
    for spec in mine:
        if spec in done:
            continue
        prune38.set_spec(raw, spec)
        t0 = time.time()
        rec(spec, strided_eval(raw, data, device, a.stride), t0)
    f.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
