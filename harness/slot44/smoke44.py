#!/usr/bin/env python3
"""smoke44.py <cfg.json> <out.json>: GPU check of selective attention on the real micro-batch shape (131,072
positions, synthetic documents of 1..6,000 tokens), compiled as rx7q compiles the model.

For sel_impl flex and dense: loss, the gradient of every sigma and of layer 3's query projection with sigma = 0.05,
fwd+bwd seconds (median of 5 after warm-up) and peak memory; plus the plain model (no sel) for the time ratio.
Run from $HP_T3/tree with the train env (hp_train_env <staged k40 package>)."""
import json
import os
import sys
import time

TREE = os.getcwd()
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [TREE, HERE, os.path.join(os.path.dirname(HERE), "slot33")]
import rx3  # noqa: E402
import arch  # noqa: E402
import speedpatch  # noqa: E402
speedpatch.install(verbose=False)
import torch  # noqa: E402
import s44  # noqa: E402


def build(cfgj, spec, impl):
    torch.manual_seed(1000)
    raw, cfg = rx3.build_model(cfgj, "bf16", torch.device("cuda"), False)
    arch.install(raw, cfg, cfgj.get("arch"), False)
    rx3.load_init(raw, cfgj["init"], True, torch.device("cuda"), False)
    if spec:
        s44.install_model(raw, dict(cfgj, _slot44={"spec": spec, "sel_impl": impl, "sel_C": 256, "sel_G": 16}), False)
        with torch.no_grad():
            for b in raw.blocks:
                if hasattr(b.attention, "s44_sigma"):
                    b.attention.s44_sigma.fill_(0.05)
    return raw


def batch(T=131072, seed=3):
    g = torch.Generator().manual_seed(seed)
    b = [0]
    while b[-1] < T:
        b.append(min(T, b[-1] + int(torch.randint(1, 6000, (1,), generator=g))))
    cu = torch.tensor([b], dtype=torch.int32)
    dev = torch.device("cuda")
    host = torch.tensor(b, dtype=torch.int64).pin_memory()
    cu_d = cu.to(dev)
    speedpatch._remember(cu_d, host)
    return dict(input_tokens=torch.randint(0, 208, (1, T), generator=g).to(dev),
                output_tokens=torch.randint(0, 208, (1, T), generator=g).to(dev),
                priors=torch.softmax(torch.randn(1, T, 208, generator=g) * 2, -1).to(torch.float16).to(dev),
                loss_mask=torch.ones(1, T, dtype=torch.bool, device=dev), cumulative_sequence_lengths=cu_d)


def run(cfgj, spec, impl, b):
    raw = build(cfgj, spec, impl)
    model = torch.compile(raw)
    times, loss = [], None
    torch.cuda.reset_peak_memory_stats()
    for i in range(7):
        raw.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        t0 = time.time()
        loss = model(**b)
        loss.backward()
        torch.cuda.synchronize()
        times.append(time.time() - t0)
    g = {}
    for n, p in raw.named_parameters():
        if "s44_sigma" in n or n == "blocks.3.attention.query_projection.weight":
            g[n] = p.grad.detach().float().clone()
    out = {"spec": spec, "impl": impl, "loss": float(loss), "s_fwd_bwd": sorted(times[2:])[len(times[2:]) // 2],
           "first_s": times[0], "peak_GB": torch.cuda.max_memory_allocated() / 1e9}
    del model, raw
    torch.cuda.empty_cache()
    return out, g


def main():
    cfgj = json.load(open(sys.argv[1]))
    b = batch()
    res = {}
    if os.environ.get("SMOKE_SKIP_PLAIN") != "1":
        res["plain"], _ = run(cfgj, "", "", b)
        print(json.dumps(res["plain"]), flush=True)
    grads = {}
    for impl in ("dense", "flex"):
        try:
            res[impl], grads[impl] = run(cfgj, "sel", impl, b)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            res[impl] = {"error": repr(e)[:2000]}
        print(json.dumps(res[impl]), flush=True)
    if "dense" in grads and "flex" in grads:
        cmp = {}
        for n in grads["dense"]:
            a, c = grads["dense"][n], grads["flex"][n]
            cmp[n] = {"rel_err": float((a - c).norm() / (a.norm() + 1e-30)), "norm_dense": float(a.norm())}
        res["grad_cmp"] = cmp
        res["loss_rel_diff"] = abs(res["flex"]["loss"] - res["dense"]["loss"]) / abs(res["dense"]["loss"])
        print(json.dumps({"grad_cmp": cmp, "loss_rel_diff": res["loss_rel_diff"]}), flush=True)
    json.dump(res, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
