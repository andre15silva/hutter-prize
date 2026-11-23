#!/usr/bin/env python3
"""prof33.py <cfg.json> [steps]: where does a rung step spend its GPU time? Forward + backward of the model of cfg.json
on real micro-batches of the staged package (env PKG / TFT_DATA_DIR / PK_DUMP_DIR, as for training), eager and
compiled, with torch.profiler: prints ms/step and the top CUDA kernels. No optimizer step (Muon on matrices of this
size is negligible). Run from $HP_T3/tree."""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import rx3  # noqa: E402
import arch  # noqa: E402
import speedpatch  # noqa: E402
speedpatch.install()
speedpatch.install_pkd()
import torch  # noqa: E402
from tft import runner as tftrun  # noqa: E402


def main():
    cfgj = json.load(open(sys.argv[1]))
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    dev = torch.device("cuda", 0)
    torch.cuda.set_device(0)
    torch.manual_seed(1)
    raw, cfg = rx3.build_model(cfgj, "bf16", dev, True)
    arch.install(raw, cfg, cfgj.get("arch"), True)
    data = tftrun.make_data_loader(1, dev, 0, 1)
    groups = list(data._iter_micro_batch_articles(range(min(data.n_articles, 4000)), drop_last=True))[: steps + 4]
    mbs = [data._make_micro_batch(g) for g in groups]

    def run(model, n):
        torch.cuda.synchronize()
        t0 = time.time()
        for mb in mbs[:n]:
            loss = model(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                         output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                         override_window_size=None)
            loss.backward()
        torch.cuda.synchronize()
        return (time.time() - t0) / n

    raw.train()
    for name, model in (("eager", raw), ("compiled", torch.compile(raw))):
        run(model, 3)
        ms = run(model, steps) * 1000
        print("%s: %.1f ms per micro-batch (fwd+bwd), peak mem %.2f GB" % (name, ms, torch.cuda.max_memory_allocated() / 1e9),
              flush=True)
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
            run(model, 4)
        print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=25), flush=True)


if __name__ == "__main__":
    main()
