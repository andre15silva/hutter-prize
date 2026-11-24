#!/usr/bin/env python3
"""test44.py: CPU tests of slot 44's changes (run with the train env: source harness/gpu/train_env.sh).

  math    selective attention: blocked F / dense blocked attention / checkpointed dense vs Leviathan's O(T^2)
          pseudocode (values and gradients, float64), windows and documents included; flex forward on CPU
  model   the k40 rung parent on CPU (fla kernels replaced by pysrc/kda_reference.py, sdpa attention, naive AttnRes):
          every feature is function-preserving at insertion; gradients reach every new parameter; tieK
  optim   AdEMAMix with alpha 0 == FastMuon / AdamW; alpha > 0 moves; state_dict round trip == uninterrupted; wd
"""
import copy
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
T3 = os.environ.get("HP_T3") or os.path.join(os.environ["HP_WORK"], "train", "3_train")
sys.path[:0] = [os.path.join(T3, "tree"), HERE, os.path.join(os.path.dirname(HERE), "slot33"),
                os.environ.get("TFT_TREE") or os.path.join(os.environ["HP_WORK"], "train", "tree")]
os.environ.setdefault("TFT_GEOMETRY", "poc8m_w2048")
torch.set_num_threads(8)
FAILS = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)


# ------------------------------------------------------------------------------------------------ math
def t_math():
    import s44
    g = torch.Generator().manual_seed(0)
    for (T, H, Hkv, D, W, C, docs) in [(300, 3, 1, 8, 64, 32, [0, 40, 41, 200, 300]),
                                       (257, 2, 2, 4, 100, 16, [0, 257]),
                                       (130, 3, 1, 5, 2048, 64, [0, 7, 130])]:
        q = torch.randn(T, H, D, generator=g, dtype=torch.float64, requires_grad=True)
        k = torch.randn(T, Hkv, D, generator=g, dtype=torch.float64, requires_grad=True)
        v = torch.randn(T, Hkv, D, generator=g, dtype=torch.float64, requires_grad=True)
        cu = torch.tensor([docs], dtype=torch.int32)
        doc = s44.doc_ids_of(cu, T)
        sig = torch.tensor([0.37], dtype=torch.float64, requires_grad=True)
        sc = D ** -0.5
        ref = s44.naive_selective_attention(q.detach(), k.detach(), v.detach(), doc, W, sc, float(sig), 0)
        # naive with a differentiable sigma for the gradient reference
        out_d = s44.dense_selective_attention(q, k, v, doc, W, C, sc, sig, 0)
        check(torch.allclose(out_d, ref, atol=1e-10), "dense blocked == naive (T %d W %d C %d): max %.2e"
              % (T, W, C, (out_d - ref).abs().max()))
        out_c = s44._dense_ckpt(q, k, v, doc, W, C, sc, sig, 3)
        check(torch.allclose(out_c, ref, atol=1e-10), "checkpointed dense == naive: max %.2e" % (out_c - ref).abs().max())
        w = torch.randn(out_d.shape, generator=g, dtype=torch.float64)
        g1 = torch.autograd.grad((out_d * w).sum(), [q, k, v, sig])
        g2 = torch.autograd.grad((out_c * w).sum(), [q, k, v, sig])
        # naive gradient with sigma as a tensor
        def naive_sig(q_, k_, v_, s_):
            Tn = q_.shape[0]
            kk, vv = (k_.expand(-1, H, -1), v_.expand(-1, H, -1)) if Hkv == 1 else (k_, v_)
            lg = torch.einsum("ihd,jhd->hij", q_, kk) * sc
            i = torch.arange(Tn).view(Tn, 1)
            j = torch.arange(Tn).view(1, Tn)
            valid = (j <= i) & (i - j < W) & (doc.view(Tn, 1) == doc.view(1, Tn))
            st = torch.ones(Tn, dtype=torch.bool)
            st[1:] = doc[1:] != doc[:-1]
            S = torch.where(valid & (i != j) & ~st.view(1, Tn), lg[0].relu(), 0.0)
            Fm = torch.cumsum(S, 0) - S
            lg = (lg - s_ * Fm.unsqueeze(0)).masked_fill(~valid.unsqueeze(0), float("-inf"))
            return torch.einsum("hij,jhd->ihd", lg.softmax(-1), vv)
        g3 = torch.autograd.grad((naive_sig(q, k, v, sig) * w).sum(), [q, k, v, sig])
        for nm, a, b, c in zip("qkvs", g1, g2, g3):
            check(torch.allclose(a, c, atol=1e-9) and torch.allclose(b, c, atol=1e-9),
                  "grad %s dense/ckpt == naive: %.2e %.2e" % (nm, (a - c).abs().max(), (b - c).abs().max()))
        # sigma = 0: plain windowed document attention
        z = s44.dense_selective_attention(q, k, v, doc, W, C, sc, torch.zeros(1, dtype=torch.float64), 0)
        z0 = s44.naive_selective_attention(q.detach(), k.detach(), v.detach(), doc, W, sc, 0.0, 0)
        check(torch.allclose(z, z0, atol=1e-10), "sigma 0 == plain attention: max %.2e" % (z - z0).abs().max())
    # flex forward on CPU (backward is GPU-only): score_mod with the blocked F
    try:
        from pysrc.attention_function import make_flex_attention_block_mask
        T, H, D, W = 512, 3, 8, 200
        s44.SEL["C"] = 128
        q = torch.randn(1, T, H, D, generator=g)
        k = torch.randn(1, T, 1, D, generator=g)
        v = torch.randn(1, T, 1, D, generator=g)
        cu = torch.tensor([[0, 100, 333, 512]], dtype=torch.int32)
        doc = s44.doc_ids_of(cu, T)
        fbm = make_flex_attention_block_mask(cumulative_sequence_lengths=cu, sequence_length=T, window_size=W,
                                             device=torch.device("cpu"))
        sig = torch.tensor([0.21])
        with torch.no_grad():
            o = s44.flex_selective(q, k, v, doc, W, D ** -0.5, sig, fbm)
            r = s44.naive_selective_attention(q[0].double(), k[0].double(), v[0].double(), doc, W, D ** -0.5, 0.21, 0)
        check(torch.allclose(o[0].double(), r, atol=2e-4), "flex (CPU forward) == naive: max %.2e" % (o[0].double() - r).abs().max())
    except Exception as e:  # noqa: BLE001
        check(False, "flex CPU forward raised %r" % (e,))
    s44.SEL["C"] = 256


# ------------------------------------------------------------------------------------------------ model
def cpu_model():
    import rx3
    import arch
    import pysrc.model as pm
    from pysrc import kda_reference as kr

    def conv(x, weight, activation=None, cu_seqlens=None, **kw):
        return kr.causal_conv1d_silu_reference(x.float(), weight.float(), cu_seqlens).to(x.dtype), None

    def kda(q, k, v, g, beta, A_log, dt_bias, use_qk_l2norm_in_kernel, use_gate_in_kernel, cu_seqlens=None, **kw):
        o = kr.kda_recurrent_reference(q.float(), k.float(), v.float(), g.float(), beta.float(), A_log, dt_bias,
                                       cu_seqlens, dtype=torch.float32)
        return o.to(q.dtype), None

    def norm_gate(self, x, g, *a, **kw):
        return kr.fused_rmsnorm_gated_reference(x, g, self.weight).to(x.dtype)
    pm.causal_conv1d = conv
    pm.chunk_kda = kda
    pm.FusedRMSNormGated.forward = norm_gate
    W = os.environ["HP_WORK"]
    cfgj = json.load(open(os.path.join(W, "runs/33-ladder/k40/ftlr0.0005/ctl/cfg.src.json")))
    raw, cfg = rx3.build_model(cfgj, "bf16", torch.device("cpu"), False)
    arch.install(raw, cfg, cfgj["arch"], False)
    arch.IMPL = "naive"
    object.__setattr__(cfg, "attention_implementation", "sdpa")
    return raw, cfg, cfgj


def batch(T=384, seed=1):
    g = torch.Generator().manual_seed(seed)
    tok = torch.randint(0, 208, (1, T), generator=g)
    out = torch.randint(0, 208, (1, T), generator=g)
    pri = torch.softmax(torch.randn(1, T, 208, generator=g) * 2, -1).to(torch.float16)
    cu = torch.tensor([[0, 90, 91, 300, T]], dtype=torch.int32)
    return dict(input_tokens=tok, priors=pri, loss_mask=torch.ones(1, T, dtype=torch.bool), output_tokens=out,
                cumulative_sequence_lengths=cu)


def t_model():
    import rx3
    import s44
    W = os.environ["HP_WORK"]
    parent = os.path.join(W, "runs/33-ladder/k40/scratch/ctl.c128/train/model.tch")
    b = batch()
    raw, cfg, cfgj = cpu_model()
    rx3.load_init(raw, parent, True, torch.device("cpu"), False)
    with torch.no_grad():
        L0 = raw(**b).item()
    print("plain loss %.6f nats (sum over %d)" % (L0, b["input_tokens"].shape[1]))
    for spec, tol in (("vmix", 0.0), ("vres", 0.0), ("vmix,vres", 0.0), ("sel", 2e-3), ("sel,vmix,vres", 2e-3)):
        r2, _, cj = cpu_model()
        rx3.load_init(r2, parent, True, torch.device("cpu"), False)
        cj = dict(cj, _slot44={"spec": spec, "sel_impl": "dense", "sel_C": 128, "sel_G": 2})
        s44.install_model(r2, cj, False)
        with torch.no_grad():
            L1 = r2(**b).item()
        check(abs(L1 - L0) <= tol * abs(L0) + 1e-6, "insertion %-14s function-preserving: %.6f vs %.6f (rel %.1e)"
              % (spec, L1, L0, abs(L1 - L0) / abs(L0)))
        # move the new parameters off their init: loss changes, every new parameter gets a gradient
        news = {n: p for n, p in r2.named_parameters() if "s44_" in n or ".q_v." in n}
        with torch.no_grad():
            for n, p in news.items():
                if "q_v" in n:
                    p.add_(torch.randn_like(p) * 0.5)
                elif "sigma" in n:
                    p.fill_(0.05)
                else:
                    p.fill_(0.3)
        L2 = r2(**b)
        L2.backward()
        nog = [n for n, p in news.items() if p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().sum() == 0]
        check(abs(L2.item() - L0) > 1e-4 * abs(L0) and not nog,
              "%-14s %d new params all get finite nonzero grads, loss moved %.5f -> %.5f %s"
              % (spec, len(news), L0, L2.item(), nog))
        unused = [n for n, p in r2.named_parameters() if p.grad is None]
        check(not unused, "%-14s no unused parameters (DDP-safe): %s" % (spec, unused[:5]))
    # tieK
    import tie44
    import tempfile
    d = tempfile.mkdtemp()
    tie44.tie08.cmd_sim_init(type("A", (), {"warm": parent, "out": os.path.join(d, "tavgk.tch"), "layout": "T2K"})(),
                             True)
    sd = torch.load(os.path.join(d, "tavgk.tch"), map_location="cpu", weights_only=True)
    ks = tie44.tied_keys(sd)
    r3, _, cj = cpu_model()
    n0 = sum(p.numel() for p in r3.parameters())
    rx3.load_init(r3, os.path.join(d, "tavgk.tch"), True, torch.device("cpu"), False)
    desc = s44.install_model(r3, dict(cj, _slot44={"spec": "tieK"}), False)
    n1 = sum(p.numel() for p in r3.parameters())
    exp_rm = sum(sd[k].numel() for k in ks)
    names = sorted({k.split(".", 2)[2] for k in ks})
    check(n0 - n1 == exp_rm and desc["tieK"]["tensors"] == 48 and len(ks) == 48,
          "tieK: %d tensors (6 pairs x 8), %d params removed (%.1f %% of %d); names %s"
          % (desc["tieK"]["tensors"], n0 - n1, 100 * (n0 - n1) / n0, n0, names))
    mlp_tied = any(r3.blocks[l].mlp.up.weight is r3.blocks[l + 8].mlp.up.weight for l in range(8))
    att_tied = any(r3.blocks[l].attention.query_projection.weight is r3.blocks[l + 8].attention.query_projection.weight
                   for l in (3, 7))
    kda_tied = all(r3.blocks[l].attention.value_projection.weight is r3.blocks[l + 8].attention.value_projection.weight
                   for l in (0, 1, 2, 4, 5, 6))
    check(kda_tied and not mlp_tied and not att_tied, "tieK ties KDA pairs only (MLPs and softmax layers untied)")
    p0 = torch.load(parent, map_location="cpu", weights_only=True)
    partner_mlp = lambda k: ".mlp." in k and int(k.split(".")[1]) >= 8  # noqa: E731  (units permuted, same function)
    tied = set(ks) | {k.replace("blocks.%d." % (a + 8), "blocks.%d." % a) for k in ks for a in range(8)
                      if k.startswith("blocks.%d." % (a + 8))}
    diff = [k for k in sd if k not in tied and not partner_mlp(k) and not torch.equal(sd[k], p0[k])]
    perm_ok = all(torch.equal(sd[k].float().sort(0)[0], p0[k].float().sort(0)[0]) for k in sd
                  if partner_mlp(k) and k.endswith("up.weight"))
    check(not diff and perm_ok, "tavgk: untied tensors as in the parent (partner MLPs only unit-permuted): %s" % diff[:5])
    with torch.no_grad():
        Lt = r3(**b).item()
    print("tieK init loss %.4f vs parent %.4f (damage, expected)" % (Lt, L0))


# ------------------------------------------------------------------------------------------------ optim
def t_optim():
    import rx3
    import s44
    import fastmuon
    import pysrc.optimizer as po
    from pysrc.optimizer import AdamWConfig, MuonConfig, OptimizerConfig
    W = os.environ["HP_WORK"]
    parent = os.path.join(W, "runs/33-ladder/k40/scratch/ctl.c128/train/model.tch")
    fastmuon.install(verbose=False)
    orig = po.make_optimizers

    def build(spec):
        raw, cfg, cj = cpu_model()
        rx3.load_init(raw, parent, True, torch.device("cpu"), False)
        po.make_optimizers = orig
        s44.patch_optimizers(spec, False)
        o = po.make_optimizers(raw, OptimizerConfig(
            learning_rate_multiplier_schedule=lambda f: 1.0,
            second_order_config=MuonConfig(base_learning_rate=5e-4, weight_decay=0.1, momentum=0.95,
                                           adjust_lr_fn="match_rms_adamw"),
            adamw_config=AdamWConfig(base_learning_rate=5e-4, weight_decay=0.01, betas=(0.95, 0.99))))
        po.make_optimizers = orig
        return raw, o

    def run(raw, o, n, seed=0):
        g = torch.Generator().manual_seed(seed)
        for _ in range(n):
            for p in raw.parameters():
                p.grad = torch.randn(p.shape, generator=g).to(p.dtype) * 0.01 + 0.003
            o.step()
            o.zero_grad()

    ra, oa = build({})
    rb, ob = build({"spec": "adm", "adm_alpha": 0.0, "adm_beta3": 0.999, "adm_warm": 5})
    run(ra, oa, 4)
    run(rb, ob, 4)
    dm = max((a - b).abs().max().item() for (n, a), b in zip(ra.state_dict().items(), rb.state_dict().values()))
    check(dm < 1e-6, "adm alpha 0 == FastMuon + AdamW after 4 steps (max |diff| %.2e)" % dm)
    rc, oc = build({"spec": "adm", "adm_alpha": 5.0, "adm_beta3": 0.999, "adm_warm": 3})
    run(rc, oc, 4)
    dm = max((a - b).abs().max().item() for a, b in zip(ra.state_dict().values(), rc.state_dict().values()))
    check(dm > 1e-5, "adm alpha 5 moves the weights differently (max |diff| %.2e)" % dm)
    # round trip: 3 steps, save, rebuild, load, 3 more == 6 straight
    rd, od = build({"spec": "adm", "adm_alpha": 5.0, "adm_beta3": 0.999, "adm_warm": 4})
    run(rd, od, 6, seed=7)
    re_, oe = build({"spec": "adm", "adm_alpha": 5.0, "adm_beta3": 0.999, "adm_warm": 4})
    g = torch.Generator().manual_seed(7)

    def steps(raw, o, n, g):
        for _ in range(n):
            for p in raw.parameters():
                p.grad = torch.randn(p.shape, generator=g).to(p.dtype) * 0.01 + 0.003
            o.step()
            o.zero_grad()
    steps(re_, oe, 3, g)
    sd_m = copy.deepcopy(re_.state_dict())
    sd_o = copy.deepcopy({"so": oe.second_order.state_dict(), "aw": oe.adamw.state_dict()})
    rf, of = build({"spec": "adm", "adm_alpha": 5.0, "adm_beta3": 0.999, "adm_warm": 4})
    rf.load_state_dict(sd_m)
    of.second_order.load_state_dict(sd_o["so"])
    of.adamw.load_state_dict(sd_o["aw"])
    steps(rf, of, 3, g)
    dm = max((a - b).abs().max().item() for a, b in zip(rd.state_dict().values(), rf.state_dict().values()))
    check(dm < 1e-7, "adm state_dict round trip == uninterrupted (max |diff| %.2e); t=%s" %
          (dm, of.second_order.param_groups[0].get("s44_t")))
    rw, ow = build({"spec": "wd", "muon_wd": 0.4})
    check(ow.second_order.param_groups[0]["weight_decay"] == 0.4 and ow.adamw.param_groups[0]["weight_decay"] == 0.01,
          "wd: Muon weight decay 0.4, AdamW unchanged")
    print("beta3 schedule (b1 .95 -> b3 .999, T 100):", [round(s44.beta3_at(t, 0.95, 0.999, 100), 5) for t in (0, 25, 50, 99, 100)])


if __name__ == "__main__":
    which = sys.argv[1:] or ["math", "model", "optim"]
    for w in which:
        print("== %s" % w, flush=True)
        {"math": t_math, "model": t_model, "optim": t_optim}[w]()
    print(json.dumps({"ok": not FAILS, "fails": FAILS}))
    sys.exit(1 if FAILS else 0)
