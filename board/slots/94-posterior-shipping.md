# Slot 94 — ship a posterior, not a point (fresh explorer, round 6, theme: redesign ≥ 0.5 MB)

**Status:** claimed 2026-12-08.

## Approach
Today the programs ship a point estimate of the weights: int4 codes on a round-to-nearest grid, entropy coded at
≈ 3.17 bits/weight. The MDL alternative (Hinton & van Camp 1993; MIRACLE, Havasi et al. 2019) ships a *sample from
a trained posterior* q(w) by relative-entropy (bits-back style) coding with shared randomness: the cost is KL(q‖p)
per block instead of −log p(ŵ) of a grid point, there is no grid, and every weight gets its own precision for free.
That is a different representation of what is shipped, not a different grid. The decoder regenerates each block's
sample from its index with a seeded PRNG (cheap); the encoder's search is offline.

Arithmetic (upper bound): an entropy-coded scalar quantiser loses at most 0.254 bits/weight to the rate–distortion
bound at high rate (1.53 dB); 8.7 M weights × 0.254 bits × 2 copies ≈ 0.55 MB of S at equal distortion. Adaptive
per-weight precision is the only other source of gain, and the size term already moves insensitive weights to code 0.

## What I deliberately do not assume
* that the shipped weights must lie on a grid or have one precision per row;
* that the rate–distortion gap measured on Gaussian textbooks applies to these tensors (I measure it on them);
* that "retraining erased the quantiser gains" (slots 23, 48, 73) transfers to a posterior: it is a claim to check.

## Falsifying experiment (≤ 10 % of budget, exact arithmetic on existing weights)
For every quantised tensor of the shipped int4 model and of its bf16/QAT latent weights: the actual code entropy
(rate R) and the mean-squared error D of round-to-nearest at the shipped scales, against the Shannon lower bound
R_SLB(D) = h(W) − ½·log2(2πe·D) (and the exact R(D) of a fitted Laplacian/GG source). Gain ceiling =
Σ_tensors n·(R − R(D)) bits, × 2 copies.
**Kill line:** if the ceiling is < 0.5 MB of S (< 0.23 bits/weight averaged), the family is dead before retraining
is even considered (retraining has so far only shrunk quantiser gains).

## Untried families (my pre-claim list)
2. seeded random base + coded residual (overlaps 10: small base = dither, large = random features);
3. coder-value-weighted training loss (overlaps 09/67, ≤ 0.2 MB);
4. precision vs parameter count (int6/int8 at fewer params; overlaps 28/45/46/67);
5. meta-learned online adaptation / cross-document fast weights (07/10/55 measured small);
6. external pretraining text at equal bytes (≈ 0, capacity-limited);
7. hierarchical / bidirectional coding order (no free lunch);
8. decoder-side weight synthesis (dataset distillation, hypernetwork);
9. depth:width at fixed bytes (≤ 0.15 MB);
10. memorisation economics on ladder rungs (in-sample vs held-out documents).
