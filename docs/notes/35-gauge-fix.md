# Slot 35 (fresh explorer): geometry of the loss around the shipped int4 codes: gauge fixing, soft coding, coupled rounding (all negative or thin)

Branch `exp/35-gauge-fix` (worktree `$HP_WORK/wt/35`, code in `harness/explore35/`). Evidence is in `$HP_RUNS/s35/`.
CPU use was about 6 core-hours and no GPU was used.

**What I chose not to assume.** I did not assume that the container is free of parametrisation redundancy. I did not
assume that QAT's straight-through rounding already exploits the coupling between weights. I did not assume that a
diagonal (per-weight) Fisher picture is adequate.

## 1. Gauge fixing of exact symmetries: killed by exact count (ceiling 27.7 KB of S)
The architecture comes from `pysrc/model.py` and the shipped `strict.tch`. Q/K have RMS norm and RoPE, and KDA q/k/v go
through a depthwise conv and SiLU, so no continuous gauge is left there. NP2 already codes permutations by bits-back
(−33.5 KB in 2.0). Two continuous symmetries remain:
* V/O GL(64) on the 4 softmax layers: 16,384 dof at 3.21 bits each, i.e. 6.6 KB per copy.
* The residual rotation O(192): 18,336 dof, 7.3 KB per copy.

Together they give **27.7 KB of S before any requantisation loss**. That is below the 30 KB kill line, and realising it
would still need a QAT retrain and an engine change.

## 2. Soft (relative-entropy / bits-back) coding of the codes: ceiling 55–343 KB, model-dependent
`soft35.py` (job 18446040) uses slot 31's K-FAC factors for p2l2x20 (1.01 M tokens).
* **Calibration.** The K-FAC diagonal predicts slot 31's measured midpoint-displacement loss within 17 %.
* **Curvature.** A one-step move of a weight costs 21 bits of data over the stream at the median (1 % 1.5, 99 % 262).
  15.8 % of weights are below the rate-optimal 8.7 bits.
* **Ceiling.** The setting is optimal soft q over the grid, both copies carrying the same index, and the container's
  rate table. Then the ceiling is **343 KB of S** if each continuous optimum is uniform in its rate-aware cell, 69 KB
  within ±¼ step, and **55 KB** if the codes sit at their optima. These are figures before coding overhead.
* **Overhead.** One-shot channel simulation costs about log2(KL+1)+1 bits per block. At 0.15 bit/weight/copy of gain
  this eats most of the ceiling, unless only the uncertain binary choices are coded softly.
* The decoder needs only the prior and the PRNG, and the kernels stay int4.

## 3. Coupling: gradient energy at the codes looks like independent rounding
`uvar35.py` and `coup35.py` (jobs 18446105 and 18446130) use slot 31's 4 true-point gradient shards. Products across
shards give an unbiased estimate of E[u²], where u is the diagonal Newton offset in grid steps.

| family | measured E[u²] | predicted by iid rounding in the K-FAC-coupled quadratic |
|---|---:|---:|
| mlp.up | 2.93 ± 0.14 | 1.49 |
| attention out | 2.97 | 2.07 |
| gates | 2.4–3.2 | 1.4–1.6 |
| head | 1.31 | 1.22 |
| mlp.down | 13.5 | 1.8 |
| KDA k/v/forget | 26–196 | 1.5–3.3 |

* For mlp.down and the KDA projections the excess is unexplained: subset bias (documents of ≤ 16 k rows only) or
  systematic gradients.
* The model's iid rounding loss is 3.40 MB of transformer bits. Ideal input-coupled (OBQ) rounding would leave 1.67 MB
  of it, using the LDL pivots of A.

## 4. GPTQ re-rounding of the QAT latents: NEGATIVE (ΔS ≈ −4.1 MB)
`gptq35.py` (job 18446682) runs on the latent p2l2x20 state. Its round-to-nearest output matches the exported strict
model to 0.002 bits/tok. The setup:
* GPTQ with the input covariance from 401 k tokens, damp 0.01 and act-order.
* Same grid, scales and row limits as the shipped codes.

Results:
* The layer-output error against the latent target fell to **0.48×** (median), as section 3 predicted.
* 13 % of the codes changed, and entropy rose **+368 KB per copy**.
* **Held-out loss (127 k paired tokens): +0.0724 bits/token for all layers** (MLP only +0.0378, attention only +0.0186,
  stderr ≈ 0.002).

So the latents are not a usable continuous target, and the network is co-adapted to its own round-to-nearest codes.
This is the same lesson as slot 03: the loss grows much faster than the weight error. The quadratic potentials in
sections 2–3 should therefore be read as loose upper bounds.

## What it would take / next
The remaining untested version is re-rounding toward the Newton target q − H⁻¹g using the **full-data** gradient. A
1 M-token gradient has 4–8 steps of noise per weight, and a decision needs about 0.8 of the stream. That takes one GPU
pass of gradient plus K-FAC over the package (~2–4 GPU-h), then OBQ per row at a fixed rate and a strict eval. I do not
request it: section 4 and slot 03 make its prior low. Soft coding (section 2) would only be worth building if that pass
showed codes far from their optima (large measured u), and its overhead analysis says it would recover well under the
55–343 KB ceiling.
