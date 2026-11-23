"""test31.py: cpu31 replacements against upstream's pure-PyTorch references (kda_reference.py), small sizes."""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import cpu31  # noqa: E402
from pysrc import kda_reference as R  # noqa: E402
from pysrc.attention_function import AttentionFunctionArguments, sdpa_attention_function  # noqa: E402

torch.manual_seed(0)
T, H, K = 301, 3, 64
cu = torch.tensor([0, 100, 101, 237, 301], dtype=torch.int32)
q = torch.nn.functional.silu(torch.randn(1, T, H, K))
k = torch.nn.functional.silu(torch.randn(1, T, H, K))
v = torch.nn.functional.silu(torch.randn(1, T, H, K))
g = torch.randn(1, T, H, K) * 1.4
beta = torch.sigmoid(torch.randn(1, T, H))
A_log = torch.empty(H).uniform_(1, 16).log()
dt = (torch.rand(H * K) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).exp().clamp(min=1e-4)
dt_bias = dt + torch.log(-torch.expm1(-dt))
ref = R.kda_recurrent_reference(q, k, v, g, beta, A_log, dt_bias, cu.long(), dtype=torch.float64)
o, _ = cpu31.kda_chunked(q, k, v, g, beta, A_log, dt_bias, cu_seqlens=cu)
print("kda max|d| %.3e  rms ref %.3e" % ((o.double() - ref).abs().max().item(), ref.square().mean().sqrt().item()))
# gradient flows
qq = q.clone().requires_grad_()
o, _ = cpu31.kda_chunked(qq, k, v, g, beta, A_log, dt_bias, cu_seqlens=cu)
o.square().sum().backward()
print("kda grad finite:", bool(torch.isfinite(qq.grad).all()))

x = torch.randn(1, T, 192)
w = torch.randn(192, 4) * 0.5
yr = R.causal_conv1d_silu_reference(x, w, cu.long(), dtype=torch.float64)
y, _ = cpu31.causal_conv1d_cpu(x, w, activation="silu", cu_seqlens=cu)
print("conv max|d| %.3e" % (y.double() - yr).abs().max().item())

T2 = 1300
cu2 = torch.tensor([[0, 700, 1000, 1300]], dtype=torch.int32)
qa = torch.randn(1, T2, 3, 64)
ka = torch.randn(1, T2, 1, 64)
va = torch.randn(1, T2, 1, 64)
for W in (2048, 300):
    a = AttentionFunctionArguments(implementation="sdpa", queries=qa, keys=ka, values=va, cumulative_sequence_lengths=cu2,
                                   max_variable_sequence_length=None, window_size=W, scale=None, dropout=0.0,
                                   flex_attention_block_mask=None)
    print("attn W=%d max|d| %.3e" % (W, (cpu31.attention_cpu(a) - sdpa_attention_function(a)).abs().max().item()))
