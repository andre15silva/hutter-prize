# Slot 32 — block design at fixed bytes and fixed time (fresh explorer)

Claimed 2026-11-23 04:35 UTC.

## Approach
Change *what a transformer block computes* while keeping the shipped bytes (parameter count x bits) and the
per-token CPU cost essentially unchanged: cheap token-mixing additions that small models are known to profit
from (causal short convolution / token shift before attention and MLP, "canon"-style layers; value-residual
from the first layer; gated attention output; smear gate), each adding < 0.5 % parameters and < 2 % FLOPs.
Not a size change (05/28), not weight sharing (08/25), not reach (20), not quantisation (03/04/23).

## What I deliberately do not assume
* That the leader's block design is optimal at its byte budget (only size, quantisation and training were varied).
* That results from large-model papers transfer: the regime here is a ~7.5 M-parameter model heavily overtrained
  on its own test set (memorisation), so every claim is re-measured in that regime.
* That a CPU proxy transfers to the real model: the proxy only decides whether a GPU request is worth making.

## Falsifying experiment
Matched CPU proxy: tiny copies of the leader's architecture (same block, scaled down) trained on an enwik9 slice
for many epochs (memorisation regime), baseline vs each variant at equal parameter count, 2 seeds, compare
final training-set bits/token. Kill line: no variant beats baseline by > 0.5 % of CE (~0.007 bits/token, ~0.3 MB S)
beyond seed noise. If something survives: a <= 40 GPU-h script for the lead (fine-tune / retrain the real model).

## Untried families (my list, ceilings in S)
1. Block design at fixed bytes/time (this slot): 0.6-1.9 MB.
2. Program-bytes diet (~298 KB non-weight bytes per program): 100-250 KB (overlaps 11).
3. Relative-entropy (shared-PRNG) stochastic weight coding: <= ~0.48 MB (adjacent to 23).
4. Zero-byte online CM features (match prediction/length) as transformer inputs: 0.5-1.5 MB (adjacent to 14).
5. Intra-page reordering / skeleton-first coding: 0.1-0.4 MB.
6. Deterministic int8-activation transformer kernels + a buyer for the hours: 0.5-1 MB if a buyer exists.
7. Pretrained warm-start of CM state (mixers, APM, state maps): 20-80 KB.
8. Tokeniser chosen by coded bits at fixed model bytes: 0.3-1 MB (partly 08/22).

## Result (2026-11-23T12:30Z): NEGATIVE for every affordable route, family closed
Residual zero-init q/k/v short conv in the softmax-attention layers: −1.49 % bits/token from scratch at 8 proxy epochs
(3 seeds, z ≈ −6), −0.88 % at 16 epochs (decays ~0.6× per doubling); function-preserving insertion into a trained model
+ 4 epochs: −0.02 % (canon convs −0.08 %), net ≈ 0 KB of S after the parameter cost. Head-wise / element-wise attention
gates and MLP-only canon: null. No GPU request. Details: docs/notes/32-block-design.md.
