"""CPU test of lattice_fq.py: d4box == slot 23 numpy quantiser; validity; LSQ backward matches the formula; install()
on a real pysrc Quantize module with an rx3-style qrow buffer; bake round trip (scalar round of baked/s == codes)."""
import os, sys, types
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "explore23"))
import lattice_fq as L
from lattice_rd_clamped import q_D4
torch.manual_seed(0)
x = torch.randn(5000, 4) * 4
z = L.d4box(x, -7, 7)
zn = q_D4(x.numpy().astype(np.float64), -7, 7)
assert np.array_equal(z.numpy(), zn), (z.numpy() != zn).sum()
assert ((z.sum(-1) % 2) == 0).all() and z.abs().max() <= 7
# unclamped: nearest D4 point check by brute force on a few
xs = torch.randn(200, 4) * 1.5
zs = L.d4box(xs, -50, 50)
import itertools
for k in range(200):
    best = min((sum((xs[k, j].item() - (round(xs[k, j].item()) + d[j])) ** 2 for j in range(4)), d)
               for d in itertools.product((-1, 0, 1), repeat=4)
               if (sum(round(xs[k, j].item()) + d[j] for j in range(4)) % 2) == 0)
    assert abs(best[0] - ((xs[k] - zs[k]) ** 2).sum().item()) < 1e-4
# backward
M, C = 6, 16
w = (torch.randn(M, C) * 0.1).requires_grad_()
s = torch.full((M,), 0.03).requires_grad_()
q = torch.full((M,), 7.0)
y = L.LatticeRowQuant.apply(w, s, q, -7.0, 7.0)
g = torch.randn(M, C)
(y * g).sum().backward()
xx = w.detach() / s.detach().to(torch.bfloat16).float().view(-1, 1)
zz = L.d4box(xx.view(M, C // 4, 4), -7, 7).view(M, C)
ins = (xx >= -7) & (xx <= 7)
assert torch.allclose(w.grad, g * ins)
term = torch.where(ins, zz - xx, torch.where(xx < -7, torch.full_like(xx, -7.0), torch.full_like(xx, 7.0)))
assert torch.allclose(s.grad, (g * term).sum(1) / torch.sqrt(torch.tensor(M * C * 7.0)), atol=1e-6)
# install on a real Quantize module
sys.path.insert(0, "/proj/assert-berzelius/users/x_andaf/hutter-prize-work/train/tree")
try:
    from pysrc.quantization import Quantize
    ok_q = True
except Exception as e:
    print("pysrc import failed on CPU:", repr(e)); ok_q = False
if ok_q:
    class Fake(torch.nn.Module):
        pass
    import pysrc.quantization as pq
    quant = types.SimpleNamespace(block_size=C, qmax=7, scale_dtype=torch.bfloat16, arithmetic_dtype=torch.float32, epsilon=None)
    mod = Quantize.__new__(Quantize); torch.nn.Module.__init__(mod)
    mod.quant, mod.size, mod.batched, mod.n_blocks = quant, (M, C), False, M
    mod.scale = torch.nn.Parameter(torch.full((M,), 0.03))
    mod.register_buffer("qrow", torch.full((M,), 7.0))
    mod.forward = lambda input, a, b: input
    root = torch.nn.Module(); root.add_module("quantize_weight", mod)
    n = L.install(root, rescale=True, verbose=True)
    assert n == 1 and abs(mod.scale[0].item() - 0.03 * 2 ** -0.25) < 1e-7
    out = mod(w.detach(), None, False); ints = mod(w.detach(), None, True)
    sb = mod.scale.detach().to(torch.bfloat16).float().view(-1, 1)
    assert torch.equal(out, sb * ints.float())
# bake
sd = {"a.weight": torch.randn(8, 32) * 0.05, "a.quantize_weight.scale": torch.full((8,), 0.01)}
nsd, codes = L.bake_state_dict(sd)
sb = sd["a.quantize_weight.scale"].to(torch.bfloat16).float().view(-1, 1)
assert torch.equal((nsd["a.weight"] / sb).round().clamp(-7, 7).to(torch.int64), codes["a.weight"])
print("bits d4 %.1f scalar %.1f per %d" % (L.d4_code_bits(codes["a.weight"]), L.scalar_code_bits(codes["a.weight"]), codes["a.weight"].numel()))
print("ALL OK")
