#!/usr/bin/env python3
"""rx7r_fw.py <cfg.json>: upstream's rx7r.py (QAT phase) plus slot 47's training through the coder's fast-weight head
(lit-review nncompress idea 1). Run from $HP_T3/tree (trun.sh does it).

cfg["_fw"] = {
  "slice": [d0, d1],      documents (stream order) of the fine-tune slice; epochs >= "from_epoch" iterate exactly these
  "from_epoch": E,        documents in stream order (each rank one contiguous half when world > 1); earlier epochs keep
                          upstream's permutations, so a resume from a parent state at epoch E lands on the boundary
  "beta": b,              0 = control (arm A: the FW head only runs under no_grad, for the log); > 0 = arm B: loss
                          CE_main + b * CE(mix_a p_main + (1 - mix_a) p_fw), the gradient going through the head's
                          chunked recursion (harness/fwhead/fwtorch.py) into the transformer
  "mix_a": 0.6, "chunk": 512, "kf": 1.5e-3, "layers": [12, 13, 14, 15],
  "detach": 0             1 = arm C: the mixture term with the head stop-gradiented (gradient only through p_main)
}
The returned loss VALUE is CE_main in both arms (the extra term enters only the gradient), so the trainer's log and the
watcher see the main loss. Per micro-batch sums go to <out>/fw.r<rank>.jsonl: rows, CE main / fw / mix (nats).
The FW state is carried from micro-batch to micro-batch of a rank (detached in between) and reset at each epoch start.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

import rx3  # noqa: E402  (puts the upstream tree, pysrc, on sys.path)
import rx7r  # noqa: E402
import arch  # noqa: E402
import fwtorch  # noqa: E402
from tft import runner as tftrun  # noqa: E402

CFG = json.load(open(sys.argv[1]))
FW = CFG["_fw"]
BETA = float(FW.get("beta", 0.0))
MIXA = float(FW.get("mix_a", 0.6))
CHUNK = int(FW.get("chunk", 512))
LAYERS = tuple(FW.get("layers", (12, 13, 14, 15)))
DETACH = bool(FW.get("detach", 0))
E0 = int(FW["from_epoch"])
D0, D1 = (int(v) for v in FW["slice"])
RANK = int(os.environ.get("LOCAL_RANK", "0"))
G = {"cap": {}, "on": False, "x": None, "state": None, "n_mb": 0, "per_epoch": None, "log": None, "epoch_mbs": 0}

# ---- the final residual (input of the last rms_norm of compute_last_activation) ----
_orig_rms = arch.rms_norm


def _rms(t):
    if G["on"]:
        G["x"] = t
    return _orig_rms(t)


arch.rms_norm = _rms

# ---- model: hooks on the MLP down projections, the patched forward ----
_orig_build = rx3.build_model


def build_model(*a, **k):
    raw, cfg = _orig_build(*a, **k)
    if "raw" not in G:
        G["raw"] = raw
        for li, l in enumerate(LAYERS):
            mod = raw.blocks[l].mlp.down

            def hk(m, args, out, li=li):
                if G["on"] and li not in G["cap"]:     # first call only (checkpoint recomputation runs it again)
                    G["cap"][li] = (args[0], m.quantize_activation.scale)
            mod.register_forward_hook(hk)
        orig_forward = raw.forward
        raw.forward = lambda *aa, **kk: fw_forward(raw, orig_forward, *aa, **kk)
    return raw, cfg


rx3.build_model = build_model


def fw_forward(raw, orig_forward, input_tokens, priors, loss_mask, output_tokens, cumulative_sequence_lengths,
               override_window_size=None, initialize_scales=None):
    if not (raw.training and torch.is_grad_enabled()):
        kw = {} if initialize_scales is None else {"initialize_scales": initialize_scales}
        return orig_forward(input_tokens=input_tokens, priors=priors, loss_mask=loss_mask, output_tokens=output_tokens,
                            cumulative_sequence_lengths=cumulative_sequence_lengths,
                            override_window_size=override_window_size, **kw)
    from pysrc.model import InitializeScales
    isc = initialize_scales if initialize_scales is not None else InitializeScales(None, None)
    G["cap"] = {}
    G["on"] = True
    act = raw.compute_last_activation(input_tokens=input_tokens, priors=priors,
                                      cumulative_sequence_lengths=cumulative_sequence_lengths,
                                      override_window_size=override_window_size, initialize_scales=isc)
    G["on"] = False
    xpre = G["x"]
    logits = raw.last_activation_to_logits(act, priors=priors, initialize_scales=isc)
    lossv = Fn.cross_entropy(logits.view(-1, logits.size(-1)), output_tokens.flatten(), reduction="none").float()
    mask = loss_mask.flatten()
    main = torch.where(mask, lossv, 0.0).sum()

    # ---- the FW chain over this micro-batch's scored rows, in stream order ----
    import time as _time
    torch.cuda.synchronize()
    t_fw0 = _time.time()
    if G["n_mb"] % G["per_epoch"] == 0:
        G["state"].reset_()
    G["n_mb"] += 1
    rows = mask.nonzero()[:, 0]
    y = output_tokens.flatten()[rows]
    lp_main = -lossv[rows]
    D = xpre.shape[-1]
    x = xpre.reshape(-1, D)[rows]
    idx, hv = [], []
    for li in range(len(LAYERS)):
        a, s = G["cap"][li]
        i, h = fwtorch.topk_codes(a.reshape(-1, a.shape[-1])[rows], s.detach().float().reshape(-1)[0])
        idx.append(i)
        hv.append(h)
    idx = torch.stack(idx, 1)
    hv = torch.stack(hv, 1)
    pri = priors.reshape(-1, priors.shape[-1])[rows]
    cc = torch.clamp(torch.log(pri.float()), min=raw.cfg.prior_logprob_cap)
    cc = cc - cc.mean(1, keepdim=True)
    adt = raw.cfg.activation_dtype
    pos = [0]

    def head(xn):
        c0 = pos[0]
        b = xn.shape[0]
        pos[0] += b
        z = raw.unembedding(xn.to(adt), initialize_scales=isc).float()
        w = Fn.softplus(raw.logit_mixing_head(xn.to(adt), initialize_scales=isc).float() + 0.5413248546129181)
        return z, 15.0 * torch.tanh(z / 15.0) + w * cc[c0:c0 + b]

    uq = raw.unembedding.quantize_weight
    uw = raw.unembedding.weight
    unemb_w = (uq(uw, initialize_scales_steps=None, return_ints=False) if uq is not None else uw).float()
    st = G["state"]
    if BETA > 0 and DETACH:
        # arm C: the same mixture loss, but the head is a constant (no gradient through x, h, the head or the
        # recursion): the gradient reaches the model only through p_main (mixture-aware training, no E2E)
        with torch.no_grad():
            lpf, _ = fwtorch.run_chain(st, x.detach(), idx, hv.detach(), y, head, unemb_w.detach(), chunk=CHUNK)
        lmix = torch.logaddexp(lp_main + math.log(MIXA), lpf + math.log(1 - MIXA))
        extra = -lmix.sum()
        ret = main + BETA * (extra - extra.detach())
    elif BETA > 0:
        lpf, lmix = fwtorch.run_chain(st, x, idx, hv, y, head, unemb_w, chunk=CHUNK, mix_a=MIXA, lp_main=lp_main)
        extra = -lmix.sum()
        ret = main + BETA * (extra - extra.detach())
    else:
        with torch.no_grad():
            lpf, lmix = fwtorch.run_chain(st, x.detach(), idx, hv.detach(), y, head, unemb_w.detach(), chunk=CHUNK,
                                          mix_a=MIXA, lp_main=lp_main.detach())
        ret = main
    st.detach_()
    torch.cuda.synchronize()
    t_fw = _time.time() - t_fw0
    t_mb = _time.time() - G.get("t_last", t_fw0)
    G["t_last"] = _time.time()
    if G["log"] is None:
        G["log"] = open(os.path.join(CFG["out"], "fw.r%d.jsonl" % RANK), "a")
    G["log"].write(json.dumps({"mb": G["n_mb"], "rows": int(rows.numel()), "main": float(-lp_main.detach().sum()),
                               "fw": float(-lpf.detach().sum()), "mix": float(-lmix.detach().sum()),
                               "t_fw_fwd": round(t_fw, 3), "t_since_last": round(t_mb, 3)}) + "\n")
    G["log"].flush()
    G["cap"] = {}
    G["x"] = None
    return ret


# ---- data: epochs >= E0 are in-order passes over the slice, one contiguous part per rank ----
_orig_mdl = tftrun.make_data_loader


def make_data_loader(epochs, device, rank, world):
    d = _orig_mdl(epochs, device, rank, world)
    cls = type(d)
    sl = np.arange(D0, D1, dtype=np.int64)
    orig_groups = cls._iter_batch_article_groups

    def groups(self, permutation):
        if permutation is not sl:
            yield from orig_groups(self, permutation)
            return
        A, W = self.gradient_accumulation_steps, self.world_size
        mbs = list(self._iter_micro_batch_articles(permutation.tolist(), drop_last=True))
        nb = len(mbs) // (A * W)
        for k in range(nb):
            yield [mbs[(i % W) * nb * A + k * A + i // W] for i in range(A * W)]

    cls._iter_batch_article_groups = groups
    perms = list(d._permutations)
    bpe = list(d._batches_per_epoch)
    for e in range(E0, len(perms)):
        perms[e] = sl
        bpe[e] = sum(1 for _ in d._iter_batch_article_groups(sl))
    object.__setattr__(d, "_permutations", perms)
    object.__setattr__(d, "_batches_per_epoch", bpe)
    object.__setattr__(d, "_total_batches", sum(bpe))
    G["per_epoch"] = bpe[E0] * d.gradient_accumulation_steps
    G["state"] = fwtorch.FWState(device, kf=float(FW.get("kf", 1.5e-3)))
    rows = int(d._doc_rows[D1] - d._doc_rows[D0]) if hasattr(d, "_doc_rows") else -1
    if rank == 0:
        print("FW47: epochs >= %d = in-order passes over documents %d..%d (%d rows), %d batches each (%d micro-batches "
              "per rank); beta %g mix_a %g chunk %d layers %s" % (E0, D0, D1, rows, bpe[E0], G["per_epoch"], BETA, MIXA,
                                                                   CHUNK, LAYERS), flush=True)
    return d


tftrun.make_data_loader = make_data_loader

if __name__ == "__main__":
    rx7r.main()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(0)
