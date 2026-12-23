#!/usr/bin/env python3
"""eval107.py (slot 107): eval106.py (slot 106) with ONE DOCUMENT PER BATCH and per-document bits per arm, on documents
of at most --maxlen rows, to compare with the engine (row_ce) document by document.  --docs-out writes the document list.

Original description (eval106.py):

Arms (every batched Quantize = activation quantiser; weights keep their strict int4 round-to-nearest):
  static     today's static learned scale per block (original forward, untouched)
  min        per row (token) and block: s_t = min(s_static, max|x_t|/qmax) -> same clip wherever today clips, finer
             steps on rows with a small range
  off        activation quantisers are identity (reference; slot 90 measured +0.0026 on p2l2x20)
  min_prior  'min' at the prior-embedding input only (J077 info)
  off_prior  prior-embedding input in float only (J077 info; co-adapted, so it bounds nothing by itself)
  rep        static again (CPU determinism check)
  scF        static with every scale x F (e.g. sc1.004): a 'rounding lottery' null arm, ~0 systematic effect
  minscF     'min' with the static scale x F (lottery replicate of 'min')
  min@RE / off@RE   'min' / 'off' only at sites whose module name matches the regex RE (per-site breakdown)
  minz@RE    (slot 107) 'min', but entries that round to 0 at the static scale stay 0 (the static zero set)
  zm@REZ@REM (slot 107) 'minz' at REZ and 'min' at REM
Arms are separated by ';' (a regex may contain ','); the first arm is the base of every paired difference.
Per site (static pass): share of rows with max|x| < qmax*s/4, share of entries clipped (|x/s| beyond the int range).
Documents: slot 31's sample (package documents <= 16,384 rows, permuted with seed 31), shards --shards of --nshards.
"""
import argparse, json, os, re, sys, time
sys.path.insert(0, "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/wt/31/harness/explore31")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import cpu31  # noqa: E402
from tft import runner as tftrun  # noqa: E402
from pysrc.quantization import Quantize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cfg", required=True)
ap.add_argument("--state", required=True)
ap.add_argument("--qrow", required=True)
ap.add_argument("--shards", default="10,11,12,13")
ap.add_argument("--nshards", type=int, default=20)
ap.add_argument("--tokens", type=int, default=250000)
ap.add_argument("--maxlen", type=int, default=16384)
ap.add_argument("--seed", type=int, default=31)
ap.add_argument("--batch-rows", type=int, default=4096)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--arms", default="static;min;off;min_prior;off_prior")
ap.add_argument("--out", required=True)
ap.add_argument("--docs-out", required=True)
a = ap.parse_args()
torch.set_num_threads(a.threads)
t0 = time.time()


def log(*x):
    print("[%6.0f s]" % (time.time() - t0), *x, flush=True)


raw, cfg = cpu31.build(a.cfg, a.state, a.qrow)
AQ = [(n, m) for n, m in raw.named_modules() if isinstance(m, Quantize) and m.batched]
log("activation quantisers: %d" % len(AQ))
for n, m in AQ:
    log("   %-60s size %s blocks %d x %d scale %s qmin/qmax %d/%d" % (
        n, tuple(m.size), m.n_blocks, m.quant.block_size, [round(float(v), 7) for v in m.scale.float().flatten()[:4]],
        m.quant.qmin, m.quant.qmax))
PRIOR = [n for n, _ in AQ if n.startswith("prior_embedding.")]
log("prior sites:", PRIOR)

MODE = {"arm": "static"}
STATS = {n: np.zeros(4) for n, _ in AQ}   # rows, rows small (<1/4 range), entries, entries clipped
ORIG = {}


def make_fwd(name, mod):
    orig = mod.forward
    ORIG[name] = orig
    q = mod.quant

    def fwd(input, initialize_scales_steps=None, return_ints=False):
        arm = MODE["arm"]
        if arm in ("static", "rep") and not MODE.get("stats"):
            return orig(input, initialize_scales_steps, return_ints)
        if arm.startswith("zm@"):  # slot 107: zm@REZ@REM = 'minz' at REZ, 'min' at REM
            _, rz, rm = arm.split("@", 2)
            k0 = "minz" if re.search(rz, name) else "min"
            scoped = re.search(rz, name) is not None or re.search(rm, name) is not None
        elif "@" in arm:
            k0, rx = arm.split("@", 1)
            scoped = re.search(rx, name) is not None
        else:
            k0 = arm.split("_")[0]
            scoped = arm in ("min", "off") or arm.startswith("sc") or arm.startswith("minsc") or (arm.endswith("_prior") and name in PRIOR)
        kind = k0 if scoped else "static"
        blocks = mod.reshape_input(input).to(q.arithmetic_dtype)
        s = mod.scale.view(-1).unsqueeze(0).unsqueeze(-1).to(q.scale_dtype).type_as(blocks)
        if MODE.get("stats"):
            amax = blocks.abs().amax(-1, keepdim=True)
            st = STATS[name]
            st[0] += amax.numel()
            st[1] += float((amax < q.qmax * s / 4).sum())
            r = blocks / s
            st[2] += r.numel()
            st[3] += float(((r > q.qmax + 0.5) | (r < q.qmin - 0.5)).sum())
        if kind == "static":
            return orig(input, initialize_scales_steps, return_ints)
        if kind == "off":
            return input
        if kind.startswith("minsc"):
            s = s * float(kind[5:])
            kind = "min"
        elif kind.startswith("sc"):
            s = s * float(kind[2:])
            return ((blocks / s).round().clamp(q.qmin, q.qmax) * s).to(input.dtype).view(input.shape)
        amax = blocks.abs().amax(-1, keepdim=True) / q.qmax
        st = torch.where(amax > 0, torch.minimum(s.expand_as(amax), amax), s.expand_as(amax))
        out = (blocks / st).round().clamp(q.qmin, q.qmax) * st
        if kind == "minz":  # slot 107: min-scale, but entries that round to 0 at the static scale stay 0 (same zero set)
            out = torch.where((blocks / s).round() == 0, torch.zeros_like(out), out)
        return out.to(input.dtype).view(input.shape)
    return fwd


for n, m in AQ:
    m.forward = make_fwd(n, m)

loader = tftrun.make_data_loader(1, torch.device("cpu"), 0, 1)
lens = np.diff(loader._doc_rows)
rng = np.random.default_rng(a.seed)
order = rng.permutation(len(lens))
order = order[lens[order] <= a.maxlen]
V = loader._vocabulary_size


def make_batch(docs):
    parts = [loader.zeilen(int(d)) for d in docs]
    L = sum(len(p[0]) for p in parts)
    it = torch.zeros((1, L), dtype=torch.int64)
    ot = torch.zeros((1, L), dtype=torch.int64)
    lm = torch.zeros((1, L), dtype=torch.bool)
    pr = torch.zeros((1, L, V), dtype=torch.float16)
    b, pos = [0], 0
    for eingabe, ziel, ziel_tok, bewerte, src, prior in parts:
        n = len(eingabe)
        it[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(eingabe))
        ot[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(ziel_tok))
        lm[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(bewerte))
        ps = np.where(prior >= 0, prior - 1, -1)
        ok = ps >= 0
        blk = np.asarray(loader._priors[np.where(ok, ps, 0)])
        if not ok.all():
            blk = np.array(blk, copy=True)
            blk[~ok] = loader._prior0_np
        pr[0, pos:pos + n] = torch.from_numpy(np.ascontiguousarray(blk))
        pos += n
        b.append(pos)
    return dict(input_tokens=it, output_tokens=ot, loss_mask=lm, priors=pr,
                cumulative_sequence_lengths=torch.tensor([b], dtype=torch.int32))


# slot 106's sample order (seed-31 permutation of the documents), documents of at most --maxlen rows
docs, tok = [], 0
for sh in [int(x) for x in a.shards.split(",")]:
    for d in order[sh::a.nshards]:
        if tok >= a.tokens:
            break
        docs.append(int(d))
        tok += int(lens[d])
    if tok >= a.tokens:
        break
open(a.docs_out, "w").write("".join("%d\n" % d for d in docs))
log("data: %d docs, %d rows -> %s" % (len(docs), tok, a.docs_out))
arms = a.arms.split(";")
for arm in arms:
    if "@" in arm:
        log("arm %s: %d sites: %s" % (arm, sum(re.search(arm.split("@", 1)[1], n) is not None for n, _ in AQ),
                                       [n for n, _ in AQ if re.search(arm.split("@", 1)[1], n)][:6]))
per = {arm: np.zeros(len(docs)) for arm in arms}
nsc = np.zeros(len(docs), dtype=np.int64)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)


def report(k):
    nk = nsc[:k].sum()
    res = {"n_scored": int(nk), "n_docs": k, "base_arm": arms[0],
           "bits_per_token": {arm: float(per[arm][:k].sum() / nk / np.log(2)) for arm in arms}, "arms": {}}
    for arm in arms[1:]:
        dif = (per[arm][:k] - per[arms[0]][:k]) / np.log(2)
        m = dif.sum() / nk
        r = dif - m * nsc[:k]
        se = float(np.sqrt(k / max(k - 1, 1) * (r ** 2).sum()) / nk)
        res["arms"][arm] = dict(delta=float(m), se=se)
    res["docs"] = [dict(doc=int(docs[i]), scored=int(nsc[i]), **{arm: float(per[arm][i] / np.log(2)) for arm in arms})
                   for i in range(k)]
    json.dump(res, open(a.out, "w"), indent=0)
    log("docs %d scored %d: %s" % (k, nk, "  ".join("%s %+.6f (se %.6f)" % (x, v["delta"], v["se"])
                                                    for x, v in res["arms"].items())))


with torch.no_grad():
    for i, d in enumerate(docs):
        b = make_batch([d])
        nsc[i] = int(b["loss_mask"].sum())
        for arm in arms:
            MODE["arm"] = arm
            MODE["stats"] = False
            per[arm][i] = raw(**b, override_window_size=None).item()
        if i % 20 == 19 or i == len(docs) - 1:
            report(i + 1)
log("done")
