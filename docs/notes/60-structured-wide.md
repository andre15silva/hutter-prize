# Slot 60 — structured "virtual-width" weight matrices at equal bytes (fresh explorer)

_2026-11-25. Code: branch `exp/60-structured-wide` (worktree `$HP_WORK/wt/60`), `harness/explore60/sw_proxy.py`
(slot 32's CPU replica plus `--mlp monarch|lowrank|group`), `run.sbatch`, `summ.py`. Evidence: `$HP_WORK/runs/s60/*.json`,
`logs/`. CPU ≈ 43 core-h. GPU: none._

## Answer
**Dead, by a wide margin.** In a parameter-sensitive, in-sample proxy (−20 % parameters costs 0.164 bits/token, 8.8× the
seed spread), structured "wide" MLPs at equal parameters and equal FLOPs are much *worse* than the dense MLP: a
block-diagonal (group) MLP with 2× hidden width behaves like **0.76×** the parameters, a low-rank MLP with 2× hidden width
like **0.72×**. Both lose to a dense model with 20 % fewer parameters at every epoch from 4 to 32. The kill line needed
≥ 1.05×. In the memorisation regime, stored capacity follows free parameters in dense maps; a structured map of the same
parameter count holds less. This agrees with the lit review's reading (≈ 0 per stored parameter, held-out) and is worse
in-sample. No GPU request.

## Question and arithmetic
Bytes of weights, not run time, bind the transformer (slots 28, 45). Slot 28's size trade puts the in-sample value of
parameters at roughly 5.5–8.7 MB of coded bits per e-fold of parameter count (×1.5 params ≈ −2.2 MB of bits, ×0.75 ≈
+2.5 MB). A parametrisation that behaves like ×1.05 / ×1.1 / ×1.2 more parameters at the same stored bytes would be worth
≈ 0.3 / 0.5–0.8 / 1.0–1.5 MB of S. Structured matrices (Monarch, block-diagonal "group linear" as in DeLighT, low-rank)
make a layer wider than its parameter count. The literature (lit review 41, weightcoding.md: Qiu 2406.06248) finds them
≈ dense per stored parameter on GPT-2 in the held-out regime. This slot tests the in-sample, capacity-bound regime that
the literature does not cover.

## Proxy
* Slot 32's replica (d 72, 8 layers `[KDA,KDA,KDA,attn] × 2`, ReLU² MLP 384, AttnRes, PPMd prior input and logit
  mixing; 729,334 params) on the real C40 coder stream, positions 16 M–17 M (1 M tokens), 32 epochs, batch 16 × 512,
  AdamW 2e-3 cosine. Score: in-sample bits/token over all positions after training (train = test). Settings chosen to
  make the proxy parameter-sensitive (1.4 tokens per parameter, many epochs), unlike slot 32's 6 M-token / 8-epoch
  setting, where −5 % parameters was inside the noise.
* Arms at equal MLP parameters (55,296 per layer) and equal FLOPs per token:
  * dense m384, seeds 0 and 1 (noise);
  * dense m256 (−20 % total parameters: calibrates what parameters are worth in this regime);
  * low-rank wide: up 72→33→768, down 768→33→72;
  * group (block-diagonal) wide: hidden 768 in 2 groups; hidden 1536 in 4 groups. Each layer (except the first) takes its
    groups over a fixed random permutation of the 72 residual channels and un-permutes the output, so the groups mix
    across layers;
  * Monarch (two-stage block-diagonal + transpose shuffle, full mixing) hidden 768 / 1536: cancelled, see below.

## Results
In-sample bits/token after 32 epochs (all 1 M positions), jobs 18480436/37/38/41/612:

| arm | params | final bits/token | vs dense m384 (mean of 2) | effective-parameter multiplier |
|---|---:|---:|---:|---:|
| dense m384, seed 0 | 729,334 | 1.15885 | | |
| dense m384, seed 1 | 729,334 | 1.17739 | mean 1.16812, spread 0.01855 | 1 |
| dense m256 (−20 % params) | 581,878 | 1.33208 | +0.16396 (D20 = 8.8× spread) | 0.80 (by construction) |
| group 2 × (36→384), hidden 768 | 729,334 | 1.36448 | +0.19636 (+16.8 %) | **0.763** |
| low-rank r 33, hidden 768 | 730,486 | 1.40774 | +0.23962 (+20.5 %) | **0.719** |
| group 4 groups, hidden 1536 | 729,334 | cancelled at epoch 1 (≈ 50 min/epoch on its node; would not fit 6 h) | | |
| Monarch, hidden 768 / 1536 | 729,334 | cancelled before epoch 1 (13× slower kernel, see below) | | |

Training-loss trajectories (epoch-mean train bits; same ordering at every epoch from 4 on):

| epoch | m384 s0 | m384 s1 | m256 | group 768 | low-rank 768 |
|---:|---:|---:|---:|---:|---:|
| 4 | 2.1223 | 2.1206 | 2.1272 | 2.1489 | 2.1447 |
| 8 | 1.9455 | 1.9467 | 1.9616 | 2.0039 | 2.0035 |
| 16 | 1.6099 | 1.6181 | 1.6819 | 1.7394 | 1.7580 |
| 24 | 1.3114 | 1.3261 | 1.4489 | 1.4921 | 1.5277 |
| 32 | 1.1709 | 1.1891 | 1.3414 | 1.3745 | 1.4174 |

The gap grows with training: the structured arms are not slow learners that catch up, they hold less. The multiplier
is exp(gain × ln(729,334 / 581,878) / D20).

## Conversion to S
Weak (proxy, not L0). At slot 28's slope of 5.5–8.7 MB of coded bits per e-fold of parameters, a 0.72–0.76× effective
parameter count at equal bytes is ≈ +1.5 to +2.9 MB of S (central ≈ +1.9 MB for the group arm, +2.3 MB for low-rank).
attempts.tsv rows use the central values. The sign is not in doubt; the size is only indicative.

## Notes on cost
* Monarch at these shapes is a stack of tiny matmuls (stage-1 intermediate 3,072 per row for a 72→768 map at equal
  parameters). Forward + backward on 8,192 rows: 0.73 s vs 0.056 s for the dense up-projection (13×), in both an einsum
  and a bmm implementation. On the one-core inference engine the same shape problem applies: a tall-skinny Monarch map
  needs a large intermediate, so its cost per stored weight is well above a dense int4 GEMV.
* Group-linear maps run at dense speed in training and would be a plain set of smaller dense GEMVs in the engine.

## What would change the verdict
* A structured arm that beats dense at equal parameters in a regime this parameter-sensitive. Monarch (full mixing)
  was not measured; it would need a GPU run of the proxy (≈ 0.5 GPU-h) and, if it won, a custom one-core kernel, which
  at these shapes costs ≈ 13× dense per stored weight in PyTorch. Given that both block-diagonal and low-rank lost
  20–28 % of their effective parameters, I do not request it.
* Nothing on my remaining list clears the 0.3 MB bar on paper (below), so no second family is claimed.

## Families considered (written before reading the repo), with ceilings
1. (claimed) structured / virtual-width matrices at equal bytes: 0.5–1.5 MB on paper.
2. In-context retrieval rows from decoded history, encoder picks 1 of k: 0.2–0.6 MB; slot 54 measured new inserted rows
   hurting without retraining and link-context value decaying with age; adjacent to 10/14/42.
3. Bits-back marginalisation over tokenisations: ≤ 0.1–0.3 MB, decoder cost prohibitive.
4. Columnar global layout (titles/metadata first): ≤ 0.1–0.2 MB (slot 14's oracle ≤ 100 KB).
5. Zero-byte self-ensemble of early exits in the coder: ≤ 0.05 MB (slot 53's same-weight views −0.039 %).
6. Exposure-limited memorisation (replay schedules): dead on reading (the real model has had ~700 epochs).
7. Morphological factorisation of dictionary codes: 0.1–0.3 MB, adjacent to 52.
8. Speculative decoding with encoder-sent acceptance counts: hours only, adjacent to 08.
Also checked on the prize page (hrules.htm, fetched 2026-11-25): the "comp9a = decomp9" relaxation reduces
comp9a + 2 × decomp9 to comp9a + decomp9, i.e. one shared program is still counted twice next to archive9.bhm. There
is no rule route to counting the weights once.
