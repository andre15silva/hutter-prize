#!/usr/bin/env python3
"""dyneval.py <cfg.json>: online adaptation (dynamic evaluation) of float side parameters of the deployed
transformer, simulated on a contiguous slice of the package in STREAM ORDER (slot 07). torchrun, 1 rank.

Protocol (exactly what an online coder could do): the documents of a slice are grouped, in stream order, into
chunks of at most `chunk_rows` rows (whole documents; a longer document is a chunk of its own, padded to the
next power of two). Every chunk is first SCORED with the current parameters (its nats count), then the adapted
parameters take one optimizer step on the loss of that chunk (all of its scored positions, or every `grad_every`-th
one). The next chunk is scored with the updated parameters. Documents never see their own future: the transformer
state is per document (as in training and in the coder), and parameters change only between chunks.

Base model: rx3a.build_model(00_start_arch + window 2048, phase fp32) loaded strictly from the shipped strict state
(int4 weight rows, int8 activations, fp32 arithmetic) = upstream's strict evaluation (1.4051 on the full package).
All model parameters are frozen; adapted are only
  native   regexes over named_parameters() that the C++ engine keeps in float (KDA dt_bias / decay / conv / beta /
           output-norm gain, AttnRes queries q_mix/q_mlp/q_final, the prior-mixing head logit_mixing_head)
  gain     regexes over quantised linear sites (modules with .quantize_weight): per-output-row gain, out*(1+g)
           = a change of the engine's folded fp32 row scale (the int4 codes stay as they are)
  bias     same sites: per-output-row additive bias (zero-initialised)
  lora     [{"re": regex, "r": rank}] additive low-rank adapter out += (x A^T) B^T, B = 0 at start
  udelta   true: float delta of the unembedding, logits_raw += xn dU^T (dU = 0 at start; pre-softcap)
  lbias    true: additive bias on the final logits (after prior mixing)
Optimizers (own implementation, deterministic order): sgd | adam (b1, b2, eps) | sign (sign of momentum b1)
with decay toward the start values theta <- theta - decay*(theta - theta0) after every step.

cfg keys: init, out, slices [{name, row_start, rows}], variants [{name, ...above..., opt, lr, b1, b2, eps, decay,
grad_every, chunk_rows}], chunk_rows (default 16384), ckpt_from (rows; micro-batches at least this long are
recomputed in backward, default 32768), check (true: compare the frozen sum with rx3a's forward on chunk 0).
Writes <out>/<slice>/<variant>.json (totals, timing, params) and .npz (per-chunk nats, scored, rows, docs) and
<out>/summary.json. A variant whose json exists is skipped (resumable).
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.environ["HP_T3"], "tree"))
import rx3a  # noqa: E402  (sets up the trainer tree)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from pysrc.data import MicroBatch  # noqa: E402
from tft import runner as tftrun  # noqa: E402

LN2 = math.log(2.0)


# ------------------------------------------------------------------ data
def slice_groups(data, row_start, rows, chunk_rows, split=False):
    """consecutive documents from the first one starting at >= row_start, until `rows` rows are covered;
    grouped into chunks of whole documents <= chunk_rows. A longer document is a micro-batch of its own (padded to
    the next power of two); with split=True it is scored and trained in pieces of chunk_rows positions, each piece
    a chunk of its own (the forward runs over the whole document with the current parameters; causal attention
    means a piece depends only on its prefix). Returns entries [(docs, padded size, lo, hi)]: the chunk's loss is
    taken over positions [lo, hi) of the micro-batch."""
    dr = data._doc_rows
    d0 = int(np.searchsorted(dr, row_start, side="left"))
    groups, cur, cur_len, total, d = [], [], 0, 0, d0
    n_docs = len(dr) - 1
    while total < rows and d < n_docs:
        L = int(dr[d + 1] - dr[d])
        if L > chunk_rows:
            if cur:
                groups.append((cur, chunk_rows, 0, chunk_rows))
                cur, cur_len = [], 0
            size = 1 << (L - 1).bit_length()
            if split:
                for lo in range(0, L, chunk_rows):
                    groups.append(([d], size, lo, min(L, lo + chunk_rows)))
            else:
                groups.append(([d], size, 0, size))
        else:
            if cur_len + L > chunk_rows:
                groups.append((cur, chunk_rows, 0, chunk_rows))
                cur, cur_len = [], 0
            cur.append(d)
            cur_len += L
        total += L
        d += 1
    if cur:
        groups.append((cur, chunk_rows, 0, chunk_rows))
    return groups, d0, d


def build_cache(data, groups):
    """micro-batches of the groups, kept in pinned host memory (one per distinct document list);
    returns [(micro-batch, lo, hi)]"""
    cache, built = [], {}
    keep = data.micro_batch_tokens
    for docs, size, lo, hi in groups:
        key = tuple(docs)
        if key not in built:
            object.__setattr__(data, "micro_batch_tokens", size)
            mb = data._make_micro_batch(docs)
            built[key] = MicroBatch(*(t.cpu().pin_memory() for t in (mb.input_tokens, mb.output_tokens, mb.loss_mask,
                                                                         mb.priors, mb.cumulative_sequence_lengths)))
        cache.append((built[key], lo, hi))
    object.__setattr__(data, "micro_batch_tokens", keep)
    return cache


def to_dev(mb, device):
    return MicroBatch(*(t.to(device, non_blocking=True) for t in (mb.input_tokens, mb.output_tokens, mb.loss_mask,
                                                                   mb.priors, mb.cumulative_sequence_lengths)))


# ------------------------------------------------------------ adapters
def quant_sites(raw):
    return [(n, m) for n, m in raw.named_modules()
            if getattr(m, "quantize_weight", None) is not None and getattr(m, "weight", None) is not None
            and m.weight.dim() == 2 and not hasattr(m, "num_embeddings") and "embedding" not in type(m).__name__.lower()]


class Adapt:
    """the adapted tensors of one variant: native parameters (in place) + adapter tensors (hooks)"""

    def __init__(self, raw, v, device, seed=7):
        self.raw, self.hooks, self.tensors, self.names = raw, [], [], []
        self.lbias = None
        g = torch.Generator(device="cpu").manual_seed(seed)
        params = dict(raw.named_parameters())
        pats = [re.compile(p) for p in v.get("native", [])]
        for n, p in params.items():
            if any(r.search(n) for r in pats):
                p.requires_grad_(True)
                self.tensors.append(p)
                self.names.append(n)
        sites = quant_sites(raw)
        per_site = {}
        for kind in ("gain", "bias"):
            pats = [re.compile(p) for p in v.get(kind, [])]
            for n, m in sites:
                if any(r.search(n) for r in pats):
                    t = torch.zeros(m.weight.shape[0], device=device, requires_grad=True)
                    per_site.setdefault(n, {})[kind] = t
                    self.tensors.append(t)
                    self.names.append("%s:%s" % (kind, n))
        for spec in v.get("lora", []):
            r = re.compile(spec["re"])
            for n, m in sites:
                if r.search(n):
                    d_out, d_in = m.weight.shape
                    A = (torch.randn(int(spec["r"]), d_in, generator=g) / math.sqrt(d_in)).to(device).requires_grad_(True)
                    B = torch.zeros(d_out, int(spec["r"]), device=device, requires_grad=True)
                    per_site.setdefault(n, {})["lora"] = (A, B)
                    self.tensors += [A, B]
                    self.names += ["loraA:%s" % n, "loraB:%s" % n]
        if v.get("udelta"):
            U = raw.unembedding.weight
            t = torch.zeros(U.shape, device=device, requires_grad=True)
            per_site.setdefault("unembedding", {})["udelta"] = t
            self.tensors.append(t)
            self.names.append("udelta:unembedding")
        mods = dict(raw.named_modules())
        for n, spec in per_site.items():
            self.hooks.append(mods[n].register_forward_hook(self._hook(spec)))
        if v.get("lbias"):
            self.lbias = torch.zeros(raw.cfg.vocabulary_size, device=device, requires_grad=True)
            self.tensors.append(self.lbias)
            self.names.append("lbias")
        self.theta0 = [t.detach().clone() for t in self.tensors]
        self.n_params = int(sum(t.numel() for t in self.tensors))

    @staticmethod
    def _hook(spec):
        def hook(mod, args, out):
            x = args[0]
            if "lora" in spec:
                A, B = spec["lora"]
                out = out + (x.to(A.dtype) @ A.t()) @ B.t()
            if "udelta" in spec:
                out = out + x.to(spec["udelta"].dtype) @ spec["udelta"].t()
            if "gain" in spec:
                out = out * (1.0 + spec["gain"])
            if "bias" in spec:
                out = out + spec["bias"]
            return out
        return hook

    def restore(self):
        for h in self.hooks:
            h.remove()
        with torch.no_grad():
            for t, t0 in zip(self.tensors, self.theta0):
                t.copy_(t0)
                t.requires_grad_(False)
                t.grad = None


class Opt:
    def __init__(self, tensors, theta0, v):
        self.t, self.t0 = tensors, theta0
        self.kind = v.get("opt", "adam")
        self.lr = float(v.get("lr", 1e-3))
        self.b1 = float(v.get("b1", 0.9))
        self.b2 = float(v.get("b2", 0.999))
        self.eps = float(v.get("eps", 1e-8))
        self.decay = float(v.get("decay", 0.0))
        self.clip = float(v.get("clip", 0.0))   # sgd: clip of the global gradient norm
        self.m = [torch.zeros_like(x) for x in tensors]
        self.v = [torch.zeros_like(x) for x in tensors]
        self.k = 0

    @torch.no_grad()
    def step(self):
        self.k += 1
        gs = [x.grad if x.grad is not None else torch.zeros_like(x) for x in self.t]
        if self.kind == "sgd" and self.clip > 0:
            nrm = torch.sqrt(sum((g.double() ** 2).sum() for g in gs)).item()
            if nrm > self.clip:
                gs = [g * (self.clip / nrm) for g in gs]
        for i, (x, g) in enumerate(zip(self.t, gs)):
            if self.kind == "sgd":
                u = g
            elif self.kind == "adam":
                self.m[i].mul_(self.b1).add_(g, alpha=1 - self.b1)
                self.v[i].mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
                mh = self.m[i] / (1 - self.b1 ** self.k)
                vh = self.v[i] / (1 - self.b2 ** self.k)
                u = mh / (vh.sqrt() + self.eps)
            elif self.kind == "sign":
                self.m[i].mul_(self.b1).add_(g, alpha=1 - self.b1)
                u = self.m[i].sign()
            else:
                raise ValueError(self.kind)
            x.sub_(u, alpha=self.lr)
            if self.decay:
                x.sub_(x - self.t0[i], alpha=self.decay)
            x.grad = None


# ------------------------------------------------------------- the loop
def losses(raw, mb, lbias):
    logits = raw.compute_logits(input_tokens=mb.input_tokens, priors=mb.priors,
                                cumulative_sequence_lengths=mb.cumulative_sequence_lengths, override_window_size=None)
    if lbias is not None:
        logits = logits + lbias
    V = logits.size(-1)
    return F.cross_entropy(logits.reshape(-1, V).float(), mb.output_tokens.flatten(), reduction="none")


def run_variant(raw, cache, v, device, ckpt_from):
    adapt = None
    frozen = v.get("frozen", False)
    if not frozen:
        adapt = Adapt(raw, v, device)
        opt = Opt(adapt.tensors, adapt.theta0, v)
    ge = int(v.get("grad_every", 1))
    nats = np.zeros(len(cache))
    nsc = np.zeros(len(cache), dtype=np.int64)
    ngr = np.zeros(len(cache), dtype=np.int64)
    t_f = t_b = 0.0
    lpy = []   # log p(target) of every scored position, in stream order (for post-hoc mixing analyses)
    torch.cuda.synchronize()
    pos = None
    for i, (mbh, lo, hi) in enumerate(cache):
        mb = to_dev(mbh, device)
        mask = mb.loss_mask.flatten()
        size = mask.numel()
        if lo > 0 or hi < size:
            pos = torch.arange(size, device=device)
            mask = mask & (pos >= lo) & (pos < hi)
        raw.train(not frozen and size >= ckpt_from)   # train() only switches on activation checkpointing (dropout 0)
        t0 = time.time()
        if frozen:
            with torch.no_grad():
                l = losses(raw, mb, None)
        else:
            l = losses(raw, mb, adapt.lbias)
        s = torch.where(mask, l, torch.zeros_like(l)).sum()
        lpy.append((-l.detach()[mask]).float().cpu().numpy())
        nats[i] = s.item()
        nsc[i] = int(mask.sum().item())
        torch.cuda.synchronize()
        t1 = time.time()
        t_f += t1 - t0
        if not frozen:
            gm = mask
            if ge > 1:
                gm = mask & (torch.arange(size, device=device) % ge == (i % ge))
            n_g = int(gm.sum().item())
            ngr[i] = n_g
            if n_g > 0:
                loss = torch.where(gm, l, torch.zeros_like(l)).sum() / n_g
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            t_b += time.time() - t1
        del l, s, mb
    raw.eval()
    out = {"nats": nats, "scored": nsc, "grad_pos": ngr, "t_fwd": t_f, "t_bwd": t_b, "lpy": np.concatenate(lpy)}
    if adapt is not None:
        with torch.no_grad():
            out["drift"] = {n: float((t - t0).norm() / (t0.norm() + 1e-12)) if t0.norm() > 0 else float(t.norm())
                            for n, t, t0 in zip(adapt.names, adapt.tensors, adapt.theta0)}
        out["n_params"] = adapt.n_params
        out["names"] = adapt.names
        adapt.restore()
    return out


# ------------------------------------------------------------- capture
def run_capture(raw, cache, out_path, fw_layers=(12, 13, 14, 15), topk=32):
    """frozen pass; per scored position in stream order: the final AttnRes read before the last rms_norm (x, the
    input of the engine's fast-weight head), the FW_TOPK largest relu^2 int8 codes of the MLPs of fw_layers (as the
    engine's fw_topk: ties by ascending index), the target, the priors and log p(target) of the frozen head.
    Input of fwsim.py (the coder's fast-weight head, replayed on CPU)."""
    import arch
    keep = arch.rms_norm
    box = {}

    def rn(t):
        box["x"] = t
        return keep(t)

    arch.rms_norm = rn
    caps = {}
    hooks = []
    for l in fw_layers:
        mod = raw.blocks[l].mlp.down

        def hk(m, args, outp, l=l):
            a = args[0].detach().reshape(-1, args[0].shape[-1])
            s = m.quantize_activation.scale.detach().float().reshape(-1)[0]
            q = torch.clamp(torch.round(a.float() / s), -128, 127)
            key = q * 2048 + (2047 - torch.arange(q.shape[1], device=q.device, dtype=q.dtype))
            key = torch.where(q > 0, key, torch.full_like(key, -1.0))
            v, i = torch.topk(key, topk, dim=1, sorted=False)
            code = torch.where(v > 0, q.gather(1, i), torch.zeros_like(q.gather(1, i)))
            caps[l] = (i.to(torch.int16), code.to(torch.uint8))
        hooks.append(mod.register_forward_hook(hk))
    X, I, C, Y, P, LP, DOC = [], [], [], [], [], [], []
    with torch.no_grad():
        for (mbh, lo, hi) in cache:
            assert lo == 0
            mb = to_dev(mbh, device=next(raw.parameters()).device)
            l = losses(raw, mb, None)
            mask = mb.loss_mask.flatten()
            x = box["x"].reshape(-1, box["x"].shape[-1])
            X.append(x[mask].float().cpu().numpy())
            I.append(np.stack([caps[k][0][mask].cpu().numpy() for k in fw_layers], 1))
            C.append(np.stack([caps[k][1][mask].cpu().numpy() for k in fw_layers], 1))
            Y.append(mb.output_tokens.flatten()[mask].cpu().numpy().astype(np.uint8))
            P.append(mb.priors.reshape(-1, mb.priors.shape[-1])[mask].cpu().numpy())
            LP.append((-l[mask]).float().cpu().numpy())
            cu = mb.cumulative_sequence_lengths.flatten()
            docid = torch.searchsorted(cu, torch.arange(mask.numel(), device=cu.device), right=True)
            DOC.append(docid[mask].cpu().numpy().astype(np.int32) + 1000000 * len(DOC))
    for h in hooks:
        h.remove()
    arch.rms_norm = keep
    np.savez(out_path, x=np.concatenate(X), idx=np.concatenate(I), code=np.concatenate(C), y=np.concatenate(Y),
             prior=np.concatenate(P), lpy=np.concatenate(LP), doc=np.concatenate(DOC))
    return int(sum(len(y) for y in Y))


def main():
    cfgj = json.load(open(sys.argv[1]))
    dist.init_process_group(backend="nccl")
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    assert world == 1, "dyneval is sequential by construction: one rank"
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    out = cfgj["out"]
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(int(cfgj.get("seed", 1)))
    raw, cfg = rx3a.build_model(cfgj, "fp32", device, True)
    assert cfg.dropout == 0.0
    sd = torch.load(cfgj["init"], map_location=device, weights_only=True)
    sd = {k: v for k, v in sd.items() if not k.endswith(".qrow")}
    raw.load_state_dict(sd, strict=True)
    for p in raw.parameters():
        p.requires_grad_(False)
    raw.eval()
    qmods = {n for n, m in raw.named_modules() if getattr(m, "quantize_weight", None) is not None}
    inv = {"quant_sites": {n: list(m.weight.shape) for n, m in quant_sites(raw)},
           "float_params": {n: int(p.numel()) for n, p in raw.named_parameters()
                            if not n.endswith(".scale") and n.rsplit(".", 1)[0] not in qmods}}
    json.dump(inv, open(os.path.join(out, "inventory.json"), "w"), indent=1)
    data = tftrun.make_data_loader(1, device, rank, world)
    ckpt_from = int(cfgj.get("ckpt_from", 32768))
    summary = json.load(open(os.path.join(out, "summary.json"))) if os.path.exists(os.path.join(out, "summary.json")) else {}
    for sl in cfgj["slices"]:
        so = os.path.join(out, sl["name"])
        os.makedirs(so, exist_ok=True)
        by_chunk = {}
        for v in cfgj["variants"]:
            key = (int(v.get("chunk_rows", cfgj.get("chunk_rows", 16384))), bool(v.get("split", False)))
            by_chunk.setdefault(key, []).append(v)
        for (K, split), vs in sorted(by_chunk.items()):
            todo = [v for v in vs if not os.path.exists(os.path.join(so, v["name"] + ".json"))]
            if not todo:
                continue
            t0 = time.time()
            groups, d0, d1 = slice_groups(data, int(sl["row_start"]), int(sl["rows"]), K, split)
            cache = build_cache(data, groups)
            meta = {"slice": sl, "chunk_rows": K, "split": split, "doc_first": d0, "doc_end": d1, "n_chunks": len(groups),
                    "rows": int(data._doc_rows[d1] - data._doc_rows[d0]),
                    "padded_rows": int(sum(g[1] for g in groups)), "load_s": time.time() - t0,
                    "sizes": {str(s): sum(1 for g in groups if g[1] == s) for s in sorted({g[1] for g in groups})}}
            print("SLICE", json.dumps(meta), flush=True)
            if cfgj.get("check", True) and not os.path.exists(os.path.join(so, "check_%d.json" % K)):
                mb = to_dev(cache[0][0], device)
                with torch.no_grad():
                    ref = raw(input_tokens=mb.input_tokens, priors=mb.priors, loss_mask=mb.loss_mask,
                              output_tokens=mb.output_tokens, cumulative_sequence_lengths=mb.cumulative_sequence_lengths,
                              override_window_size=None).item()
                    mine = torch.where(mb.loss_mask.flatten(), losses(raw, mb, None), 0.0).sum().item()
                chk = {"rx3a_forward_nats": ref, "dyneval_nats": mine, "rel": abs(ref - mine) / abs(ref)}
                print("CHECK", json.dumps(chk), flush=True)
                json.dump(chk, open(os.path.join(so, "check_%d.json" % K), "w"))
                if chk["rel"] > 1e-6:
                    print("WARNING: dyneval's loss path differs from rx3a's forward", flush=True)
            for v in todo:
                t0 = time.time()
                if v.get("capture"):
                    n = run_capture(raw, cache, os.path.join(so, v["name"] + ".capture.npz"))
                    json.dump({"name": v["name"], "variant": v, "meta": meta, "n_rows": n, "wall_s": time.time() - t0},
                              open(os.path.join(so, v["name"] + ".json"), "w"), indent=1)
                    print("CAPTURE", n, "rows", time.time() - t0, "s", flush=True)
                    continue
                r = run_variant(raw, cache, v, device, ckpt_from)
                tot_n, tot_s = float(r["nats"].sum()), int(r["scored"].sum())
                res = {"name": v["name"], "variant": v, "meta": meta, "bits_per_tok": tot_n / tot_s / LN2,
                       "nats": tot_n, "n_scored": tot_s, "grad_pos": int(r["grad_pos"].sum()),
                       "t_fwd": r["t_fwd"], "t_bwd": r["t_bwd"], "wall_s": time.time() - t0,
                       "n_params": r.get("n_params", 0), "drift": r.get("drift"),
                       "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30}
                np.savez(os.path.join(so, v["name"] + ".npz"), nats=r["nats"], scored=r["scored"],
                         grad_pos=r["grad_pos"], lpy=r["lpy"],
                         rows=np.array([int(data._doc_rows[g[0][-1] + 1] - data._doc_rows[g[0][0]]) if g[3] - g[2] == g[1]
                                        else g[3] - g[2] for g in groups]),
                         first_doc=np.array([g[0][0] for g in groups]), lo=np.array([g[2] for g in groups]))
                json.dump(res, open(os.path.join(so, v["name"] + ".json"), "w"), indent=1)
                summary.setdefault(sl["name"], {})[v["name"]] = {k: res[k] for k in
                                                                ("bits_per_tok", "n_scored", "t_fwd", "t_bwd", "n_params")}
                summary[sl["name"]][v["name"]]["chunk_rows"] = K
                summary[sl["name"]][v["name"]]["split"] = split
                json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
                print("RESULT", json.dumps({k: res[k] for k in ("name", "bits_per_tok", "n_scored", "grad_pos", "t_fwd",
                                                                 "t_bwd", "wall_s", "n_params", "peak_mem_gb")}),
                      flush=True)
            del cache
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
