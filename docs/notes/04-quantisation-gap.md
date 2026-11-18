# Slot 04 — notes on the quantisation gap (lead)

Status: reading and hypotheses only; nothing measured yet. Needs the L0 verifier (slot 01) and a
full-precision parent checkpoint (first 4-GPU slot).

## What the baseline does (read from `compressor/training/tf/3_train/tree/`)
* **Weights**: LSQ-style fake quantisation with one learned bfloat16 scale per matrix row, symmetric
  integer grid clamped to ±qmax, straight-through gradients (`fakequant.py`). qmax per row comes from
  a Fisher-weighted rate–distortion allocation over the levels {1, 3, 7} at a budget of 1.00× uniform
  4-bit (`fisher_alloc_a.py`); in the shipped model 99.75 % of rows ended at qmax = 7.
* **Activations**: int8 (256 levels), one scale per column block.
* **Size term** (`c1_rate_v2.py`): a differentiable estimate of the order-0 entropy of the quantised
  symbols, pooled over six coder pools, added to the loss with λ = 2.7e-9 nats per weight bit,
  softmax temperature 0.25. Its code already accepts qmax ∈ {1, 3, 7, 15, 31}.
* **Inference kernel** (`compressor/src/tf1/opt/qmat_dense.cpp`, `qmat.h`): weights are stored
  unpacked, one int8 per weight, and multiplied with `vpmaddubsw`; several products are accumulated in
  16-bit lanes before widening, which is only safe because |w| ≤ 7.

## Hypotheses (unmeasured)
H1. **The ±7 clamp, not the entropy budget, is what hurts.** With an entropy coder and a rate term,
    the cost of a weight is −log2 p(symbol), not its nominal width, so a wider grid (qmax 15 or 31)
    at the *same* average entropy lets rare large weights exist instead of being clipped, and lets
    the row scale shrink for resolution where the Fisher information is high. Classical result:
    entropy-coded uniform quantisation without overload is within 0.25 bit/sample of the
    rate–distortion bound; a 15-level clamped grid is not. Test: short QAT from the same parent with
    levels {7} vs {7, 15, 31} at matched final container bytes; compare strict cross-entropy.
    Engine caveat: wider weights need earlier widening in the 16-bit accumulation (2·31·255 = 15,810
    per product pair), or a sparse "outlier" side matrix; cost must be measured by slot 02's harness.
H2. **λ is not at the optimum.** At the shipped point one more container byte buys ≈1.2 payload bytes
    but costs 2 (beehive's matched experiment), so a stronger size term should win until that ratio
    reaches 2. Test: 3 values of λ (1×, 2×, 4×) in short matched QAT runs; rank with the proxy.
H3. **Part of the gap is activation quantisation or the uncooled parent**, not weight precision. Test
    (eval-only, cheap): evaluate the parent with (a) weights quantised, activations float;
    (b) activations quantised, weights float. This tells us where to spend training effort.

## Planned order
1. H3 decomposition (eval-only) on the first parent checkpoint.
2. H2 and H1 as short matched QAT arms (same parent, same number of epochs, different λ / levels).
3. Only the winning configuration gets a long QAT finish.
