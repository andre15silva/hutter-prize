# Slot 31: lossless conditional coding of comp9's weight copy (enwik9 gradients as side information) — NEGATIVE

Branch `exp/31-condweights` (worktree `$HP_WORK/wt/31`, code in `harness/explore31/`, commit 9243a0c), evidence
`$HP_RUNS/s31/`. CPU only, 25 core-hours in total.

## The idea (slot 30's "midpoint" method)
comp9 reads enwik9, so it could store its own copy of the container conditionally on statistics of enwik9 and
decode it bit-exactly; archive9 keeps the plain copy. The scheme tested: decode everything except the magnitude-LSB
of each weight with |q| ≥ 2 (pairs {2,3} {4,5} {6,7}, sign known), put every such weight at the midpoint of its pair,
compute the gradient g of the training loss on N tokens, and code the true LSB with sign(g·sign q) and |g| as
context. If the true weight is the upper level, the loss should fall toward it, so g·sign q < 0 predicts "upper".

Not assumed: that a raw LSB plane carries bits; that a context model fitted on the coded weights is honest.

## Measurements
**1. Exact baseline** (`cost31.py`, job 18426618). The writer was re-run on the decoded p2l2x20 container
(97ed942a…) with every int4 symbol's −log2 P recorded from the adaptive count trees before each update. The
re-encode is byte-identical (3,483,102 B). The int4 payload is **3,406,939 B = 2.949 bits/weight** (97.8 % of the
container). Symbol shares: 0 26.9 % (1.88 bits each), ±2 41.1 % (2.28), ±4 12.2 % (4.03), ±7 7.9 % (4.60), ±5 5.9 %,
±6 3.3 %, ±3 2.7 %, ±1 0.07 %. The pair choice costs **465.7 KB** under a sequential adaptive coder with context
(pair, the shipped width bucket). This is the most that the LSB scheme can save. The order-0 split of the other
candidate partitions: {0,2}{4,7} 983 KB, {0,1}{2,3}… 479 KB.

**2. Model on CPU** (`cpu31.py`). The real rx3a model is used with the decoded container (`convert_weights.sh`,
integer check 155/155, mismatch 0). It runs fully in PyTorch on CPU. Chunked KDA vs upstream's fp64 per-step
reference: max |d| 3.9e-8. Conv, norm-gate and windowed attention: ≤ 1e-6. With the weight quantizers bypassed
(w = q·s), the loss is bit-identical to the strict model. The CPU loss on sampled documents is 1.43–1.53 bits/token.
Gradients come from 20 shards × 250 k scored positions. The documents are a seeded random sample of those ≤ 16,384
rows, which hold 78 % of rows. Jobs 18426661 (24 tasks) and 18426687.

**3. Results** (`ana31.py`, jobs 18426752/755/756, `$HP_RUNS/s31/r1/report.json`). All coders are sequential and
adaptive in container order. The |g| bins are label-free quantiles, so nothing is fitted on the bits being coded.

| side information (all weights at the midpoint) | N scored | agreement | saving vs 465.7 KB |
|---|---:|---:|---:|
| sign(g) + |g| bin | 0.25 M | 51.4 % | 0.46 KB |
| " | 1.0 M | 51.9 % | 0.86 KB |
| " | 2.5 M | 52.1 % | 1.06 KB |
| " | 5.1 M | 52.2 % | **1.15 KB** |
| K-FAC preconditioned g (G⁻¹ g A⁻¹ or g A⁻¹, factors from 1 M tokens, damping 0.001–0.1) | 5.1 M | 52.7–53.0 % | **2.1–2.6 KB** |
| diagnostic: g at the *decoded* weights | 1.0 M | 49.8 % | −0.04 KB |
| isolated bound: only 4 tensors at the midpoint, rest exact (2.mlp.up, 5.KDA q, 7.attn v, 12.mlp.down) | 1.0 M | 53.3 % | +0.06 KB on 22 KB |
| same 4 tensors when all are displaced | 1.0 M | 51.5 % | −0.01 KB |

* **The signal saturates with N.** From 2.5 M to 5 M tokens the gain grows by 9 %. It is limited by interference: the
  other 6.7 M weights are displaced by half a step at the same time. It is not limited by token noise. g at the true
  point carries no LSB information, and its two disjoint 0.5 M halves have cosine 0.139.
* Best families: unembedding 58–62 %, the last-token tables ~62 %. MLP up/down 52.7 / 51.7 % (K-FAC 53.3 / 53.2 %).
* With the other tensors exact (sequential decoding), agreement is 53.3 % at 1 M and still rising, roughly as √N
  (+0.020 at 0.25 M, +0.033 at 1 M). An optimistic extrapolation gives ~65 % at 20 M tokens *per tensor*, which is
  ≈ 0.065 bit per choice ≈ **55 KB** for all 6.7 M choices. That would still be below the kill line, and it needs one
  pass per tensor group (155 × the budget).

**Kill line (100 KB at 5 M tokens, trend not above it at the budget): failed by ~40×** (2.6 KB measured, saturating).
Strong for this partition and these features, with exact baselines. Not measured: the {0,±2} decision (a full
2-unit displacement on 41 % of weights, so its interference would be worse) and a separate Fisher-diagonal
normaliser (K-FAC already includes the curvature scale).

## Costs (had it survived)
* **comp9 time:** the forward is 26.5 h for 544 M rows. An optimised one-core backward is ~1.5–2.5 M rows/h (slot 12),
  so 5.3 h spare is 8–13 M rows, or ~20 M with the compressor's forward batched (slot 08). Our PyTorch pass ran at
  ~100 scored/s per core.
* **Determinism:** the decoder's features must equal the offline encoder's bit for bit on another machine. That
  needs an integer/fixed-point backward or IEEE fp32 in a fixed order (no FMA contraction, no threads, its own
  exp/log). Feasible, but it is a second numerical engine.
* **Memory:** gradients and K-FAC factors are ~40 MB plus activations of one document. This fits only with
  per-document checkpointing next to the leader's 9.77 GiB.
* **Program bytes:** a backward pass plus context coder is ~10–20 KB in comp9, which is more than the 2.6 KB gain.
* **Net S: about −10 KB** (judgement: +2.6 KB measured, minus decoder code).

## Next
Nothing in this family. Data gradients do not identify individual int4 codes of a converged size-penalised QAT
model. (Interpretation, not measured: near convergence the rate term rather than the data loss decides between neighbouring levels, so the loss is nearly flat across a half step.)
