#!/usr/bin/env python3
"""rx7r_freeze.py <cfg.json>: upstream's rx7r.py (QAT phase) unchanged, plus optional CODE FREEZING (slot 40 arm b,
post hoc: added after the flip count, not pre-registered; Nagel et al. 2022 "iterative freezing", one-shot here).

cfg["freeze_npz"] (optional): {quantizer base name: int64 [k, 2] = (flat weight index, int4 code)} (freeze_spec.py).
Before every batch and after every optimizer step, each listed latent weight is set to code * bf16(row scale), the
centre of its code's cell under the CURRENT scale, so its deployed code stays fixed whatever Muon/AdamW/the size term
do to it (the row scale itself keeps training). Without freeze_npz the run is plain rx7r (the control arm).
cfg["data_seed"] (optional) {"from_epoch": E, "seed": S}: the article permutations of epochs >= E (0-based; E = the
resume epoch) are redrawn from numpy default_rng(S) (upstream: one default_rng(0) stream for all epochs), and the
per-epoch batch counts / total are recomputed; epochs < E are untouched, so the resume point is unchanged. An
independent replicate of a continuation (different data order), not a different model init.
Run from $HP_T3/tree (trun.sh does), torchrun N ranks; identical on every rank (deterministic index_put).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import rx3  # noqa: E402
import rx7r  # noqa: E402
from pysrc import optimizer as po  # noqa: E402
from tft import runner as tftrun  # noqa: E402

CFG = json.load(open(sys.argv[1]))
FZ = CFG.get("freeze_npz")
_raw = {}
_fz = []

_orig_build = rx3.build_model


def build_model(*a, **k):
    raw, cfg = _orig_build(*a, **k)
    _raw.setdefault("m", raw)   # the trained model is the first one built (rx7r.main)
    return raw, cfg


rx3.build_model = build_model


def apply_freeze():
    if not FZ:
        return
    raw = _raw["m"]
    if not _fz:
        spec = np.load(FZ)
        params, mods = dict(raw.named_parameters()), dict(raw.named_modules())
        n = 0
        for name in spec.files:
            w = params[name + ".weight"]
            q = mods[name + ".quantize_weight"]
            a = torch.from_numpy(spec[name]).to(w.device)
            idx = a[:, 0].contiguous()
            _fz.append((w, q.scale, idx, a[:, 1].to(torch.float32), idx // w.shape[1]))
            n += idx.numel()
        if int(os.environ.get("LOCAL_RANK", "0")) == 0:
            print("FREEZE: %d codes in %d tensors fixed from %s" % (n, len(_fz), FZ), flush=True)
    with torch.no_grad():
        for w, s, idx, code, rows in _fz:
            sc = s.detach().reshape(-1).to(torch.bfloat16).float()
            w.view(-1)[idx] = (code * sc[rows]).to(w.dtype)


DS = CFG.get("data_seed")
_orig_mdl = tftrun.make_data_loader


def make_data_loader(epochs, device, rank, world):
    d = _orig_mdl(epochs, device, rank, world)
    if DS:
        e0, seed = int(DS["from_epoch"]), int(DS["seed"])
        rng = np.random.default_rng(seed=seed)
        perms = list(d._permutations)
        bpe = list(d._batches_per_epoch)
        for e in range(e0, len(perms)):
            perms[e] = rng.permutation(len(perms[e]))
            bpe[e] = sum(1 for _ in d._iter_batch_article_groups(perms[e]))
        object.__setattr__(d, "_permutations", perms)
        object.__setattr__(d, "_batches_per_epoch", bpe)
        object.__setattr__(d, "_total_batches", sum(bpe))
        if rank == 0:
            print("DATA_SEED: epochs >= %d redrawn with default_rng(%d); batches per epoch %s, total %d"
                  % (e0, seed, bpe[e0:], sum(bpe)), flush=True)
    return d


tftrun.make_data_loader = make_data_loader

_orig_step = po.Optimizers.step
_orig_sched = po.Optimizers.update_learning_rate_schedule


def step(self):
    _orig_step(self)
    apply_freeze()


def update_learning_rate_schedule(self, fraction_done):
    apply_freeze()   # before the batch's forward (covers the first batch after a load/resume)
    return _orig_sched(self, fraction_done=fraction_done)


po.Optimizers.step = step
po.Optimizers.update_learning_rate_schedule = update_learning_rate_schedule

# slot 80 (b80w finish): optional cfg["hp_muon_wd"], the Muon weight decay (rx7r hard-codes 0.1), forced in every
# FastMuon param group before each update (the resumed optimizer state would otherwise restore 0.1); the patch of
# slot 46's rx7r_wd.py / slot 80's rx7r_b80.py. Without the key this file behaves as before (stk1's recipe).
WD = CFG.get("hp_muon_wd")
if WD is not None:
    assert CFG.get("fastmuon"), "hp_muon_wd needs fastmuon (the plain Muon path is not patched)"
    import fastmuon  # noqa: E402
    _orig_fm = fastmuon.FastMuon.step
    _said = [False]

    def fm_step(self, closure=None):
        for g in self.param_groups:
            g["weight_decay"] = float(WD)
        if not _said[0] and int(os.environ.get("RANK", "0")) == 0:
            print("rx7r_freeze: Muon weight_decay forced to %g in %d param groups" % (float(WD), len(self.param_groups)), flush=True)
            _said[0] = True
        return _orig_fm(self, closure)

    fastmuon.FastMuon.step = fm_step

if __name__ == "__main__":
    rx7r.main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
