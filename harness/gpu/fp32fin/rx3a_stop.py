#!/usr/bin/env python3
"""rx3a_stop.py <cfg.json>: upstream's rx3a.py (the 07_fp32 stage) UNCHANGED in numerics, schedule and optimizer, with
four additions for slot 40 (none touches the model, the data order or the learning-rate plan):

  stop_after_epochs  N: leave the training loop after the last batch of epoch N of the configured plan (the cosine
                     plan stays that of cfg["epochs"], e.g. the first 2 epochs of upstream's 16-epoch plan). rx3a then
                     saves model.tch as usual. With eval_every 1 every epoch end 1..N gets rx3a's full (strict) eval.
  milestones         after each epoch end, rank 0 copies <out>/model.tch (rx3a's per-epoch checkpoint) to
                     <out>/milestones/eNNNN/model.tch and prints "STATE saved epoch N" (the watcher's occupancy hook).
  step field         every record of <out>/log.jsonl gets "step" (update count), which the watcher needs.
  rank check         at RANK_CHECK_STEPS (default 20,1000) every rank all-gathers a parameter checksum, as rx7r.py does.
Run from $HP_T3/tree (trun.sh does), torchrun N ranks.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3a  # noqa: E402  (sets up the trainer tree)

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
from pysrc import logger as pl  # noqa: E402
from tft import runner as tftrun  # noqa: E402

CFG = json.load(open(sys.argv[1]))
STOP = int(CFG.get("stop_after_epochs", 0)) or None
OUT = CFG["out"]
RANK_STEPS = [int(x) for x in os.environ.get("RANK_CHECK_STEPS", "20,1000").split(",") if x.strip()]

_orig_log = pl.Logger._log


def _log(self, stats):
    if "train/loss" in stats:
        self._hp_step = getattr(self, "_hp_step", 0) + 1
    stats = dict(stats, step=getattr(self, "_hp_step", 0))
    _orig_log(self, stats)


pl.Logger._log = _log


def rank_check(step):
    if not dist.is_initialized() or dist.get_world_size() < 2:
        return
    raw = tftrun._CHECKPOINT["raw_model"]
    dev = next(raw.parameters()).device
    with torch.no_grad():
        v = torch.zeros(2, dtype=torch.float64, device=dev)
        for p in raw.parameters():
            d = p.detach().double()
            v[0] += d.sum()
            v[1] += d.abs().sum()
        allv = [torch.zeros_like(v) for _ in range(dist.get_world_size())]
        dist.all_gather(allv, v)
    vals = [tuple(float(x) for x in t.tolist()) for t in allv]
    ok = all(x == vals[0] for x in vals)
    if dist.get_rank() == 0:
        print("rank check step %d (global %d): %s -> %s" % (step, step, " | ".join("%.17g/%.17g" % x for x in vals),
              "EQUAL" if ok else "DIFFER"), flush=True)
    if not ok:
        raise RuntimeError("replicas differ at step %d" % step)


class StopLoader:
    """the upstream loader, iterated only up to the end of epoch STOP; everything else is delegated"""

    def __init__(self, inner, rank):
        self._inner, self._rank = inner, rank
        n = list(inner._batches_per_epoch)
        self._len = sum(n[:STOP]) if STOP else sum(n)

    def __getattr__(self, k):
        return getattr(self._inner, k)

    def __len__(self):
        return self._len

    def __iter__(self):
        step = 0
        for b in self._inner:
            if STOP and b.epoch > STOP + 1e-9:
                break
            yield b
            # here the update of b, rx3a's checkpoint and its epoch-end eval are done
            step += 1
            if step in RANK_STEPS:
                rank_check(step)
            e = float(b.epoch)
            if abs(e - round(e)) < 1e-9 and round(e) >= 1:
                k = int(round(e))
                if self._rank == 0:
                    src = os.path.join(OUT, "model.tch")
                    d = os.path.join(OUT, "milestones", "e%04d" % k)
                    os.makedirs(d, exist_ok=True)
                    shutil.copyfile(src, os.path.join(d, "model.tch.tmp"))
                    os.replace(os.path.join(d, "model.tch.tmp"), os.path.join(d, "model.tch"))
                    print("STATE saved epoch %d step %d" % (k, step), flush=True)
                if STOP and k >= STOP:
                    break


_orig_mdl = tftrun.make_data_loader


def make_data_loader(epochs, device, rank, world):
    return StopLoader(_orig_mdl(epochs, device, rank, world), rank)


tftrun.make_data_loader = make_data_loader

if __name__ == "__main__":
    rx3a.main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)   # the loader's prefetch thread may still wait on its queue after the early stop
