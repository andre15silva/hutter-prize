#!/usr/bin/env python3
"""gpu_selftest.py: do the GPU kernels the cmix-neif trainer needs run here?  Exit 0 only if all do.

1. torch.compile on CUDA (inductor -> triton -> a C compiler for the launcher stubs)
2. flash-attn varlen, bf16, causal window (the attention layers of the bf16/qat phases)
3. fla.ops.attnres fused kernel, forward + backward (attention residuals, arch.py impl "fused")
4. fla.ops.kda chunk_kda, forward + backward, with cu_seqlens (the 12 KDA layers)
5. compiled flex_attention with a block mask (the attention layers of the fp32 phase / strict evaluation)
"""
import sys
import time
import traceback

import torch

fails = []


def stage(name):
    def deco(fn):
        t = time.time()
        try:
            fn()
            torch.cuda.synchronize()
            print("SELFTEST ok   %-28s %.1f s" % (name, time.time() - t), flush=True)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print("SELFTEST FAIL %-28s" % name, flush=True)
            fails.append(name)
    return deco


print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0), flush=True)
dev = torch.device("cuda")
T, D, H, K = 8192, 192, 3, 64
cu = torch.tensor([0, 3000, 3001, 7000, T], dtype=torch.int32, device=dev)


@stage("torch.compile (triton)")
def _():
    f = torch.compile(lambda a, b: (a * b).sin().sum(-1))
    x = torch.randn(256, 256, device=dev)
    assert torch.allclose(f(x, x), (x * x).sin().sum(-1), atol=1e-4)


@stage("flash_attn varlen bf16")
def _():
    from flash_attn import flash_attn_varlen_func
    q = torch.randn(T, H, K, device=dev, dtype=torch.bfloat16, requires_grad=True)
    kv = torch.randn(T, 1, K, device=dev, dtype=torch.bfloat16)
    o = flash_attn_varlen_func(q=q, k=kv, v=kv, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=1 << 17,
                               max_seqlen_k=1 << 17, window_size=(2047, 0), causal=True)
    o.float().sum().backward()
    assert torch.isfinite(q.grad.float()).all()


@stage("fla attnres fused")
def _():
    from fla.ops.attnres import fused_attnres
    src = [torch.randn(1, T, D, device=dev, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]
    q = torch.randn(D, device=dev, requires_grad=True)
    w = torch.ones(D, device=dev)
    o = fused_attnres(q, [s.contiguous() for s in src], w, rms_eps=1e-6)
    lg = torch.stack([(s.float() @ q) * torch.rsqrt(s.float().square().mean(-1) + 1e-6) for s in src], 0)
    ref = (lg.softmax(0).unsqueeze(-1) * torch.stack([s.float() for s in src], 0)).sum(0)
    err = (o.float() - ref).abs().max().item()
    assert err < 0.1, err
    o.float().sum().backward()
    assert torch.isfinite(q.grad).all()
    print("   attnres max |fused - reference| = %.4f (bf16)" % err, flush=True)


@stage("fla chunk_kda")
def _():
    from fla.ops.kda import chunk_kda
    mk = lambda: torch.randn(1, T, H, K, device=dev, dtype=torch.bfloat16, requires_grad=True)  # noqa: E731
    q, k, v, g = mk(), mk(), mk(), mk()
    beta = torch.rand(1, T, H, device=dev, dtype=torch.bfloat16)
    a_log = torch.zeros(H, device=dev)
    dt_bias = torch.zeros(H * K, device=dev)
    o, _ = chunk_kda(q=q, k=k, v=v, g=g, beta=beta, A_log=a_log, dt_bias=dt_bias, use_qk_l2norm_in_kernel=True,
                     use_gate_in_kernel=True, cu_seqlens=cu.long())
    o.float().sum().backward()
    assert torch.isfinite(o.float()).all() and torch.isfinite(q.grad.float()).all()


@stage("flex_attention compiled")
def _():
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention
    fa = torch.compile(flex_attention)
    n = 4096

    def mask(b, h, qi, ki):
        return (ki <= qi) & (qi - ki < 2048)
    bm = create_block_mask(mask, None, None, n, n, device=dev)
    q = torch.randn(1, H, n, K, device=dev)
    o = fa(q, q, q, block_mask=bm)
    assert torch.isfinite(o).all()


print("SELFTEST", "PASSED" if not fails else "FAILED: " + ", ".join(fails), flush=True)
sys.exit(1 if fails else 0)
