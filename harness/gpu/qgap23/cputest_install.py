"""CPU test (slot 23): build upstream's QAT model (rx3a.build_model, phase qat), install the mixed grid (rx3.install_mixed,
shipped qrow.npz), load the shipped strict.tch (quantizer scales), then lattice_fq.install(rescale=False) and check on every
per-row weight quantizer of the real model: the forward equals s*D4box(w/s), return_ints gives valid D4 codes in [-7,7],
backward runs; plus the count of installed quantizers (expected 155). Run from $HP_T3/tree."""
import json, os, sys
sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import rx3a, rx3
import lattice_fq as L
from pysrc.quantization import Quantize
T3 = os.environ["HP_T3"]; ST = os.path.join(os.environ["HP_TRAIN"], "state/neif2-shipped")
cfgj = json.load(open(os.path.join(T3, "chain/00_start_arch.json")))
cfgj["overrides"]["window_size"] = 2048
raw, cfg = rx3a.build_model(cfgj, "qat", torch.device("cpu"), True)
rx3.install_mixed(raw, os.path.join(ST, "qrow.npz"), True)
sd = torch.load(os.path.join(ST, "strict.tch"), map_location="cpu", weights_only=True)
missing, unexpected = raw.load_state_dict(sd, strict=False)
print("load: missing %d unexpected %d" % (len(missing), len(unexpected)), missing[:3], unexpected[:3])
n = L.install(raw, rescale=False, verbose=True)
assert n == 155, n
mods = {nm: m for nm, m in raw.named_modules() if isinstance(m, Quantize) and hasattr(m, "qrow") and not m.batched}
params = dict(raw.named_parameters())
chk = 0
for nm, m in mods.items():
    wn = nm[: -len(".quantize_weight")] + ".weight"
    if wn not in params:
        continue
    w = params[wn]
    y = m(w, None, False)
    z = m(w.detach(), None, True)
    s = m.scale.detach().view(-1).to(torch.bfloat16).float().view(-1, 1)
    assert torch.equal(y.detach().float(), (s * z.float()).to(y.dtype).float()), nm
    assert ((z.view(-1, 4).sum(1) % 2) == 0).all() and z.abs().max() <= 7, nm
    y.float().square().sum().backward()
    assert w.grad is not None and m.scale.grad is not None, nm
    chk += 1
print("checked %d real weight quantizers: forward == s*D4, codes valid, grads present" % chk)
# shipped weights are on the scalar grid: fraction of 4-groups that D4 must move
moved = sum(int(((L.d4box((params[nm[:-16] + ".weight"].detach().float() / m.scale.detach().view(-1).to(torch.bfloat16).float().view(-1, 1)).view(-1, 4), -7, 7) - (params[nm[:-16] + ".weight"].detach().float() / m.scale.detach().view(-1).to(torch.bfloat16).float().view(-1, 1)).round().view(-1, 4)).abs().sum(1) > 0).sum()) for nm, m in mods.items() if nm[:-16] + ".weight" in params)
print("4-groups moved off the scalar grid (shipped weights):", moved)
print("ALL OK")
