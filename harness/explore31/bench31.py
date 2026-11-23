import os, sys, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import cpu31
from pysrc.attention_function import AttentionFunctionArguments
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
H, K = 3, 64
for T in (4096, 8192, 16384):
    cu = torch.tensor([0, T // 3, T], dtype=torch.int32)
    q, k, v, g = (torch.randn(1, T, H, K, requires_grad=True) for _ in range(4))
    beta = torch.rand(1, T, H, requires_grad=True)
    A_log = torch.zeros(H); dtb = torch.zeros(H * K)
    t = time.time(); o, _ = cpu31.kda_chunked(q, k, v, g, beta, A_log, dtb, cu_seqlens=cu); t1 = time.time()
    o.sum().backward(); t2 = time.time()
    qa = torch.randn(1, T, 3, 64, requires_grad=True); ka = torch.randn(1, T, 1, 64, requires_grad=True); va = torch.randn(1, T, 1, 64, requires_grad=True)
    a = AttentionFunctionArguments(implementation="sdpa", queries=qa, keys=ka, values=va, cumulative_sequence_lengths=cu.view(1, -1),
                                   max_variable_sequence_length=None, window_size=2048, scale=None, dropout=0.0, flex_attention_block_mask=None)
    t3 = time.time(); y = cpu31.attention_cpu(a); t4 = time.time(); y.sum().backward(); t5 = time.time()
    x = torch.randn(1, T, 192, requires_grad=True); w = torch.randn(192, 4, requires_grad=True)
    t6 = time.time(); yc, _ = cpu31.causal_conv1d_cpu(x, w, cu_seqlens=cu); yc.sum().backward(); t7 = time.time()
    print("T %d: kda fwd %.2f bwd %.2f | attn fwd %.2f bwd %.2f | conv %.2f" % (T, t1 - t, t2 - t1, t4 - t3, t5 - t4, t7 - t6), flush=True)
