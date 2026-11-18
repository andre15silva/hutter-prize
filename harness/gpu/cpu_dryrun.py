#!/usr/bin/env python3
"""cpu_dryrun.py <cfg.json made by mkcfg.py> : everything of an rx3a.py evaluation that runs without a GPU.

Builds the model of the configuration on the CPU with upstream's rx3a.build_model, loads the init state with
upstream's load_init (strict as configured), builds the package loader (tft.runner.make_data_loader, the
loader the evaluation uses), counts documents / micro-batches / scored positions over the whole package and
then attempts one forward pass, which is EXPECTED to stop at the first GPU-only kernel (reported, not an error).
Run from $HP_T3/tree with the environment of train_env.sh (hp_train_env <flat package dir>)."""
import json
import os
import sys
import time

sys.path.insert(0, os.getcwd())
import torch  # noqa: E402

import rx3a  # noqa: E402
from tft import runner as tftrun  # noqa: E402

cfgj = json.load(open(sys.argv[1]))
dev = torch.device("cpu")
t = time.time()
raw, cfg = rx3a.build_model(cfgj, cfgj["phase"], dev, True)
rx3a.load_init(raw, cfgj["init"], bool(cfgj.get("init_strict", False)), dev, True)
print("model: phase %s, %d parameters, window %d, attention %s, built+loaded in %.1f s"
      % (cfgj["phase"], sum(p.numel() for p in raw.parameters()), cfg.window_size, cfg.attention_implementation,
         time.time() - t), flush=True)
t = time.time()
data = tftrun.make_data_loader(1, dev, 0, 1)
groups = list(data._iter_micro_batch_articles(range(data.n_articles), drop_last=False))
print("loader: %d documents, %d tokens, %d evaluation micro-batches of %d, %d optimizer batches per epoch (1 rank), %.1f s"
      % (data.n_articles, data.n_tokens, len(groups), data.micro_batch_tokens, data._batches_per_epoch[0],
         time.time() - t), flush=True)
t = time.time()
scored = rows = 0
every = max(1, len(groups) // int(os.environ.get("DRYRUN_MB", "8")))
for gi in range(0, len(groups), every):          # a sample of micro-batches, built exactly as the evaluation builds them
    mb = data._make_micro_batch(groups[gi])
    scored += int(mb.loss_mask.sum())
    rows += int(mb.cumulative_sequence_lengths[0, len(groups[gi])])
    assert mb.priors.shape == (1, data.micro_batch_tokens, 208) and torch.isfinite(mb.priors.float()).all()
    assert int(mb.output_tokens.max()) < 208
print("micro-batches sampled: %d of %d, rows %d, scored %d, %.1f s" % (len(range(0, len(groups), every)), len(groups),
                                                                         rows, scored, time.time() - t), flush=True)
mb = data._make_micro_batch(groups[0])
try:
    raw.eval()
    with torch.no_grad():
        loss = raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask, output_tokens=mb.output_tokens,
                   cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
    print("CPU forward ran: loss/token %.6f nats" % (loss.item() / max(1, int(mb.loss_mask.sum()))), flush=True)
except Exception as e:  # noqa: BLE001
    import traceback
    tb = traceback.extract_tb(e.__traceback__)
    where = " <- ".join("%s:%d %s" % (os.path.basename(f.filename), f.lineno, f.name) for f in tb[-4:][::-1])
    print("CPU forward stopped (expected without a GPU): %s: %s\n  at %s" % (type(e).__name__, str(e)[:300], where), flush=True)
print("DRYRUN DONE", flush=True)
sys.stdout.flush()
os._exit(0)
