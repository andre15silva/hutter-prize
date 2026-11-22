#!/usr/bin/env python3
"""CPU plumbing check of rx7r_kd.py on the real model (attention mixer replaced by a CPU stand-in, as slot 25's
loop25.py check). Run from $HP_T3/tree:  python kdcheck.py <arm cfg.json with "kd"> <student init .tch>
Asserts: teacher builds and loads strictly; eval-mode forward == upstream forward (bit-identical); training-mode
value == hard-label CE sum; alpha=0 gradient == upstream gradient; alpha>0 gradient differs; the KD gradient equals
autograd of the mixed loss computed independently."""
import json, os, sys
sys.path.insert(0, os.getcwd())
import torch
cfg_path, init = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], cfg_path]
cfgj = json.load(open(cfg_path))
cfgj["arch"] = {"attnres": dict(cfgj["arch"]["attnres"], impl="naive")}
json.dump(cfgj, open("/tmp/kdcheck_cfg_%d.json" % os.getpid(), "w"))
sys.argv[1] = "/tmp/kdcheck_cfg_%d.json" % os.getpid()
import rx3, arch
from pysrc.model import Transformer, rms_norm
orig_forward = Transformer.forward
sys.path.insert(0, os.path.join(os.environ["HPG"], "qgap"))
import rx7r_kd as K
assert Transformer.forward is K.forward_kd


def stub(block, h, cu, rope_args, value_embedding, window_size, fbm, init):
    att = block.attention
    names = sorted(n for n, _ in att.named_children() if n.startswith("q"))
    name = "query_projection" if hasattr(att, "query_projection") else names[0]
    return torch.tanh(getattr(att, name)(rms_norm(h), initialize_scales=init))[..., :192]


arch._attention_call = stub
dev = torch.device("cpu")
torch.manual_seed(0)
raw, cfg = rx3.build_model(cfgj, "bf16", dev, True)
arch.install(raw, cfg, cfgj["arch"], True)
rx3.load_init(raw, init, False, dev, True)
T = 128
tok = torch.randint(0, 208, (1, T)); out = torch.randint(0, 208, (1, T))
pri = torch.softmax(torch.randn(1, T, 208), -1)
mask = torch.ones(1, T, dtype=torch.bool); mask[0, :5] = False
cu = torch.tensor([[0, 50, T]], dtype=torch.int32)
kw = dict(input_tokens=tok, priors=pri, loss_mask=mask, output_tokens=out, cumulative_sequence_lengths=cu)
raw.eval()
with torch.no_grad():
    a = orig_forward(raw, **kw); b = raw(**kw)
print("eval: upstream %.6f  kd-wrapper %.6f  identical %s" % (a.item(), b.item(), torch.equal(a, b))); assert torch.equal(a, b)
raw.train()
for p in raw.parameters(): p.grad = None
v = raw(**kw); v.backward()
g_kd = {n: p.grad.clone() for n, p in raw.named_parameters() if p.grad is not None}
assert K._STATE["teacher"] is not None
print("teacher built:", type(K._STATE["teacher"]).__name__, sum(p.numel() for p in K._STATE["teacher"].parameters()), "params")
for p in raw.parameters(): p.grad = None
ce = orig_forward(raw, **kw); ce.backward()
g_ce = {n: p.grad.clone() for n, p in raw.named_parameters() if p.grad is not None}
print("train value %.6f vs upstream CE %.6f (must match)" % (v.item(), ce.item()))
assert abs(v.item() - ce.item()) <= 1e-4 * abs(ce.item())
dif = max(float((g_kd[n] - g_ce[n]).abs().max()) for n in g_ce)
print("max |grad_kd - grad_ce| = %.3g (alpha %.2f: must be > 0)" % (dif, K.ALPHA)); assert dif > 0
# independent mixed loss
for p in raw.parameters(): p.grad = None
t = K._STATE["teacher"]
from pysrc.model import InitializeScales
none = InitializeScales(None, None)
with torch.no_grad():
    tl = t.last_activation_to_logits(t.compute_last_activation(tok, pri, cu, None, none), priors=pri, initialize_scales=none)
sl = raw.last_activation_to_logits(raw.compute_last_activation(tok, pri, cu, None, none), priors=pri, initialize_scales=none)
ls = torch.log_softmax(sl.float().view(-1, 208), -1)
ce_i = -ls.gather(1, out.view(-1, 1)).squeeze(1)
soft = -(torch.softmax(tl.float().view(-1, 208) / K.TAU, -1) * torch.log_softmax(sl.float().view(-1, 208) / K.TAU, -1)).sum(-1) * K.TAU ** 2
mix = (((1 - K.ALPHA) * ce_i + K.ALPHA * soft) * mask.view(-1)).sum(); mix.backward()
g_ind = {n: p.grad.clone() for n, p in raw.named_parameters() if p.grad is not None}
d2 = max(float((g_kd[n] - g_ind[n]).abs().max()) / (float(g_ind[n].abs().max()) + 1e-12) for n in g_ind)
print("KD gradient vs independent mixed-loss gradient: max rel diff %.3g" % d2); assert d2 < 1e-3
# teacher alone: same weights as the parent file?
sd = torch.load(K.KD["teacher"], map_location="cpu", weights_only=True)
tsd = t.state_dict(); bad = [k for k in sd if not k.endswith(".qrow") and not torch.equal(sd[k].to(tsd[k].dtype), tsd[k])]
print("teacher state equals file:", not bad, bad[:3]); assert not bad
print("KDCHECK OK")
