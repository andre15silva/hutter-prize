# Slot 90 (fresh, round 5, theme: the int4 gap): continuous corrections on frozen int4 codes — KILLED

_2026-12-08. Branch `exp/90-gap-anatomy` (worktree `$HP_WORK/wt/90`, `harness/slot90/`: `ana90.py` cross-fitted K-FAC
gains, `prep90.py` correction builder, `eval90.py` held-out CPU scorer on slot 31's PyTorch model). Evidence
`$HP_WORK/runs/90-gap/` (`ana_p2l2x20.json`, `corr_p2l2x20_g0.01.pt`, `sweep1.json`, `sym1.json`, `actoff1.json`, logs).
CPU only, ≈ 4 core-hours (jobs 18650390, 18650405, 18650409 (void: sbatch split the spec at commas), 18650445,
18650659, 18650660). No GPU._

## Scope
Slot 89 (lower slot) claimed the same theme minutes later and keeps the anatomy (tensors, tokens, coder price, RD
audit). Slot 90 kept two things:
* **(a) Is the gap all weights?** Yes, by reading: slot 04 H3 (shipped weights: activation quantizers off +0.0030,
  QAT-phase vs fp32 arithmetic 0.00027) and slot 45 M3a (p2l2x20, activations float +0.0024). Re-measured here on a
  held-out CPU slice: activation quantizers off +0.0026 bits/token (1.475450 vs 1.472820). No non-weight share.
* **(b) Is the int4 point locally improvable by continuous (fp) corrections that leave the codes alone?** Row scales
  and column scales (zero or few bytes), rank-r fp adapters (r(m+n) values per matrix), and, as a bound, every weight free.
  No closed family tested additions on top of a frozen grid. If the int4 point sat on a slope of the continuous loss,
  slot 72's "price of the container's bits" would be wrong in a cheap way.

## What I did not assume
That QAT leaves the int4 point stationary for the continuous loss (it is not: the size term and the clamp hold weights
away from it); that the K-FAC Fisher is the right curvature (slots 31/48 used it; it is tested here).

## Method
* **Data:** slot 31's p2l2x20 gradients at the true int4 weights (4 disjoint shards, 1,013,000 scored positions of
  random training documents ≤ 16,384 rows) and its K-FAC factors (A = Σxxᵀ, G = Σeeᵀ, 148 linear layers, 1.01 M
  tokens, at the midpoint weights).
* **Cross-fitted prediction (in-sample, full data, second order):** per matrix M_k = Ḡ^{-1/2} g_k Ā^{-1/2}; local Newton
  gain ½‖M̄‖² estimated by ½·mean_{k<l}⟨M_k, M_l⟩ (no noise bias); rank-r: subspace from one shard pair, value on the other.
* **Validation:** the Newton directions built from all 4 shards (damping 0.01), applied as w_eff + α·dW and scored on
  held-out documents (shards 10–11, 60 documents, 132,914 scored positions, paired with the base 1.472820 bits/token).

## Numbers
**Prediction (K-FAC, cross-fitted, γ = 0.01; bits/token):** every weight free 0.704 (noise-inflated self-product 39.1);
row scales 0.0234; column scales 0.0161; rank 1 / 2 / 4 / 8 / 16 adapters 0.031 / 0.038 / 0.047 / 0.061 / 0.082.
Taken at face value: rank-1 adapters −1.2 MB of S and free row scales −1.0 MB. Results ×10 the int4 gap
(full 0.70 vs gap 0.064) already show the quadratic model is wrong.

**Held-out measurement (Δ bits/token vs base; negative = better):**

| correction | α = 0.001 | 0.003 | 0.01 | 0.03 | 0.1 | 0.3 | best | K-FAC curvature too low by |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| row scales (0 B) | | −0.00006 | −0.00021 | +0.00010 | +0.0094 | +0.085 | −0.0002 | ×15 |
| column scales (38,352 values) | −0.00013 | −0.00041 | −0.00053 | −0.00094 | +0.0036 | +0.053 | −0.0009 | ×5–15 |
| column scales, −α | | −0.00025 | +0.00026 | +0.00150 | | | | |
| rank-1 adapters (76 k values) | | −0.00017 | +0.0062 | +0.056 | +0.41 | | −0.0002 | ×200 |
| rank-4 adapters (304 k values) | | +0.00038 | +0.0113 | +0.097 | +0.68 | | none | ×100 |
| every weight free (bound, not shippable) | −0.0010 | +0.0032 | +0.065 | +0.55 | | | −0.0010 | ×100 |
| row scales, activations float | | | −0.00029 | +0.00007 | | | −0.0003 | ×15 |
| column scales, activations float | | −0.00010 | −0.00029 | −0.00044 | | | −0.0004 | |

* The paired noise floor is ≈ ±0.0003 bits/token (column scales at ±0.003 are both negative). The first-order slopes are
  real (column scales: antisymmetric part 0.040 bits/token per unit α at ±0.01 and ±0.03), but the true curvature along
  every direction is 5–200× what the K-FAC (empirical) Fisher says. It is not the int8 activation quantizers: with
  activations in float the row-scale curve is the same.
* **Noise-free extrapolation** (what a full-data gradient on a GPU would give): gain ≈ S/(2κ) with S the cross-fitted
  first-order signal and κ the curvature ratio: row scales 0.047/30 ≈ 0.0016, column scales 0.032/(10–30) ≈ 0.001–0.003,
  rank-1 0.062/400 ≈ 0.0002, every weight free 1.41/200 ≈ 0.007 bits/token. The last is the local value of *unlimited*
  fp precision around the int4 point: about 10 % of the gap, for a full fp copy of the weights.

## Kill lines (board/log.md 2026-12-08T11:30Z)
1. Full-rank local gain < 0.0065 bits/token → no post-hoc continuous correction can reach 0.3 MB. **Met in substance:**
   the K-FAC number (0.70) passed, but its own validation failed by ×100; measured −0.0010 at 1 M tokens, ≤ ≈ 0.007
   extrapolated to noise-free gradients, for an unshippable full fp copy.
2. Best rank-r set ΔS ≤ −300 KB at int8 bytes. **Failed:** rank 1 best −0.00017 bits/token for 76 KB per copy ⇒
   ΔS ≈ +144 KB; rank 4 never gains. Row/column scales: ≈ −0.001…−0.003 extrapolated, i.e. ≤ 45–130 KB, and partly
   what slot 40's fp32 finish already takes on b80w_fin.

## Reading (for the theme)
* **The int4 point is locally (nearly) stationary for the continuous loss.** Continuous freedom of every weight is
  worth ≈ 0.001 bits/token measured and ≈ 0.007 at best: one tenth of the gap. The bf16 parent's better loss is not a
  short continuous step away from the int4 model; the gap is non-local. This supports slot 72's reading from a
  different side, and explains why quantiser changes lose after retraining: retraining finds a new int4 point, and
  every int4 point is locally flat, so the grid's coarseness is what is paid, not a misplaced point.
* **K-FAC/empirical-Fisher curvature is 5–200× too low here**, worst along low-variance input directions (the rank-r
  adapter directions are dominated by Ā^{-1/2}). This is a general warning for every Fisher-guided method on this
  model (slot 31's LSB predictions, slot 48's K-FAC RDO that predicted ×1.9 of RTN loss against ×4.7 measured, any
  "sensitivity" ranking): predictions of gains from second-order models are optimistic by one to two orders of
  magnitude unless validated on held-out documents.
* Zero-byte scale retuning with full-data gradients (freeze codes, train row and column scales 1 epoch, ≈ 1 GPU-h) is
  the only live remnant: ≈ 0.05–0.13 MB at best, below this round's bar, and probably partly taken by the fp32 finish.
  Not requested.

## Other families considered (ceilings)
1. Non-weight numerics: 0 (dead by reading and re-measured).
2. Coder-level price of the gap; 3. tensor anatomy; 8. repeat-vs-novel split: slot 89's.
4. Low-rank fp correction at equal bytes: this note, dead (+144 KB at rank 1).
5. QAT data reweighting toward coder-relevant rows: ≤ 0.3 MB, slot 89's backup / 09's family.
6. Zero-byte bin-conditional-mean (per-level reconstruction offsets per tensor): a ≈ 15-dimensional continuous
   correction per tensor; by this note's curvature (κ ≥ 15 on structured directions) ≤ 0.001 bits/token. Dead by analogy.
7. Run time buying precision (a second zero-byte dequantisation mixed in): ≤ slot 53's −0.039 %; dead by reading.

## Next
Nothing in this family. If the lead wants the remnant: `harness/slot90/` + a frozen-code scale-only fine-tune on
b80w_fin (≈ 1 GPU-h, kill line −0.002 bits/token at 0 bytes).
