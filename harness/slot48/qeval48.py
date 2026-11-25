#!/usr/bin/env python3
"""qeval48.py <cfg.json>: slot 48 (copy of slot 45's qeval45.py + a "weights" key per variant: an .npz of float
weights (<param>.weight, already on the deployed grid L * bf16(step)) loaded over the chosen state, with every weight
quantizer of the overridden tensors switched off, so the evaluated weights are exactly the npz values).
Original doc: slot 45 M3a/M3c. Many quantisation variants of one model in ONE process (torchrun).

Built on slot 04's qeval.py (same model build, loading, quantizer handling, upstream evaluation), plus:
  * variants are applied in place and undone between evaluations (no rebuild, no reload from disk);
  * per-group operations on weight quantizers, selected by regex on the quantizer name:
      off   the group's float weights act (for the QAT state: its latent weights; for parent2: its bf16 weights)
      fine  the group on a +-(2q+1) grid at half its step (one more bit per weight, same range)
      grid  (parent state) the group on a +-q grid ("q" key) with per-row MSE steps (PTQ at another precision)
  * two weight states: "base" (the QAT state, e.g. p2l2x20 train/model.tch, scales as trained) and "parent"
    (a bf16-phase state, e.g. parent2, every weight scale set by per-row MSE on its own grid, as qeval's PTQ);
  * optional per-token output for M3c: for every scored row its target index in the package's token
    coordinates (dumpv2 `ziel`), the article id and the loss in nats (rank files <out>/tok_<variant>_r<k>.npz).

cfg keys (besides qeval's model keys: phase "fp32", overrides, arch, ve_sentinel, seed):
  base_init, mixed, parent_init, eval_stride, out,
  variants: [{"name", "state": "base"|"parent", "ops": [{"pat", "op"}], "aq_off": bool, "dump": bool}]
Writes <out>/results.jsonl (one line per variant, appended as they finish; finished variants are skipped on resume).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
import types

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3a  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import pysrc.model as pmodel  # noqa: E402
from pysrc.model import InitializeScales  # noqa: E402
from pysrc.quantization import Quantize  # noqa: E402
from tft import runner as tftrun  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))  # noqa
sys.path.insert(0, HERE)
from qeval_lib import init_weight_scales, weight_quantizers, act_quantizers, identity_forward  # noqa: E402

_CAP = {"loss": None}
_orig_ce = pmodel.cross_entropy


def _capturing_ce(*a, **k):
    out = _orig_ce(*a, **k)
    _CAP["loss"] = out
    return out


pmodel.cross_entropy = _capturing_ce


@torch.no_grad()
def group_code_stats(wqs, pat):
    """order-0 entropy (bits) and count of the integer codes of the quantizers matching pat (live rows only)"""
    hist = torch.zeros(64, dtype=torch.float64)
    nw = 0
    for name, mod, w in wqs:
        if not re.search(pat, name):
            continue
        s = mod.scale.detach().reshape(-1).to(torch.bfloat16).float()
        q = mod.qrow.float() if hasattr(mod, "qrow") else torch.full_like(s, float(mod.quant.qmax))
        safe = torch.where(s == 0, torch.ones_like(s), s)
        ints = torch.maximum(torch.minimum((w.detach().float() / safe[:, None]).round(), q[:, None]), -q[:, None])
        live = ints.abs().amax(1) > 0
        il = ints[live].long().flatten() + 31
        hist += torch.bincount(il, minlength=64).double().cpu()
        nw += int(w.numel())
    t = hist.sum()
    p = hist[hist > 0] / max(t, 1)
    H = float(-(p * p.log2()).sum()) if t > 0 else 0.0
    return {"n_weights": nw, "n_live_codes": int(t), "H_bits": H, "code_bytes": H * float(t) / 8}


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
    torch.manual_seed(int(cfgj.get("seed", 1)) * 1000 + rank)
    raw, cfg = rx3a.build_model(cfgj, cfgj.get("eval_phase", "fp32"), device, main_p)  # slot 48: rungs with d_head < 16 need "qat" (flex attention)

    # ---- base state (QAT): strict load, mixed grids
    sd = torch.load(cfgj["base_init"], map_location="cpu", weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.endswith(".qrow")}
    r = raw.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=True)
    rx3a.install_mixed(raw, cfgj["mixed"], main_p)
    wqs = weight_quantizers(raw)
    aqs = act_quantizers(raw)
    base_sd = {k: v.detach().clone() for k, v in raw.state_dict().items()}
    fwd0 = {n: m.__dict__.get("forward") for n, m in list((n, m) for n, m, _ in wqs) + aqs}
    qrow0 = {n: m.qrow.detach().clone() for n, m, _ in wqs if hasattr(m, "qrow")}

    # ---- parent state: bf16 weights, every weight scale by per-row MSE (as qeval float init, wscale "mse")
    parent_sd = None
    if cfgj.get("parent_init"):
        psd = torch.load(cfgj["parent_init"], map_location="cpu", weights_only=True)
        psd = {k: v for k, v in psd.items() if not k.endswith(".qrow")}
        r = raw.load_state_dict({k: v.to(device) for k, v in psd.items()}, strict=False)
        bad = [k for k in r.missing_keys if not re.search(r"\.quantize_\w+\.(scale|qrow)$", k)]
        assert not bad and not r.unexpected_keys, (bad[:5], r.unexpected_keys[:5])
        info = init_weight_scales(wqs, "mse", None, 1.0)
        parent_sd = {k: v.detach().clone() for k, v in raw.state_dict().items()}
        if main_p:
            print("parent loaded, missing scales %d, mse init %s" % (len(r.missing_keys), json.dumps(info)), flush=True)
        raw.load_state_dict(base_sd, strict=True)

    data = tftrun.make_data_loader(1, device, rank, world)
    groups = list(data._iter_micro_batch_articles(range(data.n_articles), drop_last=False))
    k = int(cfgj.get("eval_stride", 1))
    groups = groups[::k]

    done = set()
    resf = os.path.join(out, "results.jsonl")
    if os.path.exists(resf):
        for ln in open(resf):
            if ln.strip():
                done.add(json.loads(ln)["name"])

    for var in cfgj["variants"]:
        name = var["name"]
        if name in done:
            continue
        t0 = time.time()
        # reset
        raw.load_state_dict(parent_sd if var.get("state") == "parent" else base_sd, strict=True)
        for n, m in list((n, m) for n, m, _ in wqs) + aqs:
            if fwd0[n] is None:
                m.__dict__.pop("forward", None)
            else:
                m.forward = fwd0[n]
        for n, m, _ in wqs:
            if n in qrow0:
                m.qrow.copy_(qrow0[n])
        # ops
        touched = []
        stats_before = {}
        for op in var.get("ops", []):
            pat = re.compile(op["pat"])
            sel = [(n, m, w) for n, m, w in wqs if pat.search(n)]
            assert sel, ("no quantizer matches", op["pat"])
            if main_p and op["op"] in ("fine", "grid"):
                stats_before[op["pat"]] = group_code_stats(wqs, op["pat"])
            for n, m, w in sel:
                if op["op"] == "off":
                    m.forward = types.MethodType(identity_forward, m)
                elif op["op"] == "grid":
                    # parent state: this group on a +-q grid with its own per-row MSE step (PTQ at q)
                    with torch.no_grad():
                        m.qrow.fill_(float(op["q"]))
                    init_weight_scales([(n, m, w)], "mse", None, 1.0)
                elif op["op"] == "fine":
                    with torch.no_grad():
                        m.qrow.mul_(2).add_(1)
                        m.scale.mul_(0.5)
                else:
                    raise ValueError(op["op"])
                touched.append(n)
        if var.get("weights"):
            z = np.load(var["weights"])
            params = dict(raw.named_parameters())
            nset = 0
            with torch.no_grad():
                for n, m, w in wqs:
                    key = n[: -len(".quantize_weight")] + ".weight"
                    if key in z.files:
                        arr = torch.from_numpy(z[key]).to(device=w.device, dtype=w.dtype)
                        assert arr.shape == w.shape, (key, arr.shape, w.shape)
                        w.copy_(arr)
                        m.forward = types.MethodType(identity_forward, m)
                        nset += 1
            assert nset == len(wqs), ("weights npz covers %d of %d quantised tensors" % (nset, len(wqs)))
            touched.append("weights:%d" % nset)
        if var.get("aq_off"):
            for n, m in aqs:
                m.forward = types.MethodType(identity_forward, m)
        res = {"name": name, "state": var.get("state", "base"), "ops": var.get("ops", []),
               "aq_off": bool(var.get("aq_off")), "n_touched": len(touched)}
        if main_p:
            res["groups"] = {}
            for op in var.get("ops", []):
                g = group_code_stats(wqs, op["pat"])
                if op["pat"] in stats_before:
                    g["before"] = stats_before[op["pat"]]
                res["groups"][op["pat"]] = g
        # eval (rx3a.full_eval on the strided groups) with optional per-token capture
        dump = bool(var.get("dump"))
        raw.eval()
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)
        tok_sum = torch.zeros((), dtype=torch.float64, device=device)
        rec_art, rec_ziel, rec_loss = [], [], []
        with torch.no_grad():
            for gi in range(rank, len(groups), world):
                arts = groups[gi]
                mb = data._make_micro_batch(arts)
                _CAP["loss"] = None
                loss = raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                           output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                           override_window_size=None)
                loss_sum += loss.double()
                tok_sum += mb.loss_mask.sum().double()
                if dump:
                    per = _CAP["loss"]
                    assert per is not None and per.numel() == mb.loss_mask.numel()
                    per = per.float().view(-1).cpu().numpy()
                    pos = 0
                    for a in arts:
                        _e, ziel, _zt, bew, _src, _pr = data.zeilen(a)
                        L = len(_e)
                        bew = np.asarray(bew, bool)
                        rec_art.append(np.full(int(bew.sum()), a, np.int32))
                        rec_ziel.append(np.asarray(ziel, np.int64)[bew])
                        rec_loss.append(per[pos:pos + L][bew].astype(np.float32))
                        pos += L
        if world > 1:
            dist.all_reduce(loss_sum)
            dist.all_reduce(tok_sum)
        raw.train()
        nats = (loss_sum / tok_sum).item()
        res.update(nats_per_tok=nats, bits_per_tok=nats / math.log(2), n_scored=int(tok_sum.item()),
                   eval_stride=k, eval_s=time.time() - t0)
        if dump:
            np.savez(os.path.join(out, "tok_%s_r%d.npz" % (name, rank)), art=np.concatenate(rec_art),
                     ziel=np.concatenate(rec_ziel), loss=np.concatenate(rec_loss))
        if main_p:
            print("EVAL45", json.dumps({k2: res[k2] for k2 in ("name", "bits_per_tok", "n_scored", "eval_s")}),
                  flush=True)
            with open(resf, "a") as fh:
                fh.write(json.dumps(res) + "\n")
        dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
