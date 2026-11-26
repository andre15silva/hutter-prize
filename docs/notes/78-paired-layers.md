# Slot 78 (fresh explorer): correlated partner layers, coded conditionally — dead

_2026-11-26. Code: branch `exp/78-paired-layers@a6fd225` (worktree `$HP_WORK/wt/78`), `exp78/pairs.py`.
Outputs: `$HP_WORK/runs/78-pairs/u2.txt`, `uk.txt`. CPU ≈ 0.1 core-h (login node, < 1 min per checkpoint), no GPU._

## 0. First pick withdrawn

My first pick was "inserted context rows as the buyer of freed hours". It is slot 54's family (killed by row screen
18477231), and slots 69 and 75 had collided with it too. I withdrew it before doing any work. The rest of my list (§4)
was either below the bar on my own arithmetic or owned by another slot.

## 1. Idea

Today each layer's int4 codes are coded on their own. Slot 65 found the codes i.i.d. within a tensor. Slot 08 found
shipped partner layers unrelated: after unit matching their cosine is 0.15, which is chance level.

The idea is to make same-type layer pairs (l, l+8) correlated while every parameter stays unique, so no capacity is
removed. The partner's codes would then be coded conditionally on the anchor's. Hard tying is the ρ = 1 end of this
family and is already priced: slot 08's T2 costs +0.083 bits/token and slot 44's KDA-only tie +0.029, both worse than
the bytes they save. The interior of the family (0 < ρ < 1) had not been priced.

* **Ceiling.** The T2 pairs hold 4,521,984 partner weights, ≈ 1.81 MB of container per copy. With Gaussian weights,
  conditional coding saves s(ρ) = −½·log2(1−ρ²) bits per weight:

  | ρ | saving (bits/weight) | saving (MB of S, before any CE cost) |
  |---:|---:|---:|
  | 0.5 | 0.21 | 0.24 |
  | 0.7 | 0.49 | 0.55 |
  | 0.9 | 1.2 | 1.36 |

* **Paid route.** Pull an untied parent's partners together. On paper this loses. Interpolate the retrained cost
  quadratically in ρ to the measured hard-tie cost (T2: ≈ 0.86 B of S per partner weight at ρ = 1). The saving is
  2·s(ρ)/8 B per weight, and it loses at every ρ unless the real cost at small ρ is below 21 % of that curve. Measured
  anchors give the same answer. u2 below sits at ρ ≈ 0.29 at zero extra cost, and t2 at ρ = 1 costs +0.083. Interpolating
  in ρ² between them:

  | ρ | cost (bits/token) | cost (MB) | saving (MB) |
  |---:|---:|---:|---:|
  | 0.6 | +0.025 | 1.17 | 0.36 |
  | 0.9 | +0.066 | 3.1 | 1.36 |

* **Free route.** The only route that could reach the bar: start the pairs tied (aligned average) and train them
  untied, hoping the correlation persists at no CE cost. That is the route measured here.

## 2. Measurement

`pairs.py <ckpt>` takes every 2-D tensor of ≥ 4,096 weights shared by blocks l and l+8.
* **Quantisation.** Per-row step c·σ_row, with one global c chosen so that the partner codes have H(qB) = 3.2
  bits/weight, the leader's rate.
* **Statistics.**
  * ρ;
  * H(qB);
  * H(qB | qA) from joint counts, bias-corrected by a shuffled-anchor control;
  * H of the residual code q(B − βA);
  * the saving, which is H(qB) minus the better of the two conditional codes.
* **Checkpoints.**
  * Slot 08's full-scale `u2` (9.29 M parameters, untied, from the aligned-average T2 start of the recovery model, 28
    epochs at lr 5e-4; eval 1.4484 at e28);
  * slot 44's ladder `uk` (KDA-only pairs, untied from a tied start, 28 epochs).

**Full scale, slot 08 `u2`, T2 pairs (4,521,984 partner weights).**

| checkpoint | ρ (all) | ρ mlp.up / mlp.down | saving (bits/weight) | KB per copy | MB of S |
|---|---:|---:|---:|---:|---:|
| init (tied) | 1.000 | 1.000 / 1.000 | 3.200 | 1,809 | 3.62 |
| e10 | 0.362 | 0.399 / 0.324 | 0.110 | 62.2 | 0.124 |
| e20 | 0.298 | 0.339 / 0.257 | 0.073 | 41.2 | 0.082 |
| e28 (final) | 0.292 | 0.333 / 0.250 | **0.070** | 39.5 | **0.079** |

* Small gate matrices keep the most correlation (ρ 0.6–0.7 at e10), but they hold only 6.5 % of the weights.
* The large matrices (MLP, q/k/v/o) fall to ρ 0.19–0.40 within 10 epochs.
* The residual code q(B − βA) is no better than the context code.

**Ladder `uk` (KDA-only tie pattern, final checkpoints).** Every rung uses all of its paired matrices.

| rung | ρ | saving (bits/weight) |
|---|---:|---:|
| k40 | 0.292 | 0.061 |
| k20 | 0.263 | 0.049 |
| k10 | 0.227 | 0.037 |

The retained correlation *falls* with model size.

## 3. Verdict

The pre-registered kill line was a saving < 0.27 bits/weight at e28, or a loss of more than half from e10 to e28.
* **The first condition fires: 0.070 bits/weight ≈ 0.079 MB of S, gross.**
* The second does not quite fire (−36 % from e10 to e28). Even so, the ladder shows the retained correlation shrinking
  with size, and a shipped model trains ~25× longer than e28.
* 0.079 MB is an upper bound. It ignores what a from-scratch retrain from a tied start would cost in CE, and it would
  need that retrain (≈ 500 A100-h) to be shipped at all.

The network uses the freedom it is given: a symmetric start buys about 2 % of the partner bytes and no more.
**Family dead.** The paid route is dead on the arithmetic in §1, which is anchored on two measured points.

What this adds to the board:
* the interior of the weight-sharing axis is priced, not only its ρ = 1 end point;
* "layers are unrelated" holds even when they are *started* identical (ρ 1 → 0.36 in 10 epochs at full scale).

## 4. The rest of my list (written before reading the board)

| # | family | outcome |
|---|---|---|
| 1 | Inserted context rows as the buyer of hours | slot 54's (withdrawn) |
| 2 | Explicit long-repeat pointers | slot 18's approach. Its numbers: ≥ 128-byte matches are 1.5 % of bits at 0.03–0.05 bits/byte |
| 3 | A second model that comp9 retrains, shipped once | ≤ 0.05 MB by FLOP count; slots 12/23/69 |
| 4 | Perturbed self-ensemble on hard rows | ≤ 40 KB (slot 53's views −0.039 %) |
| 5 | Bits-back over tokenisation | ≤ 10 KB (slot 11) |
| 6 | Skeleton-first order within sentences | chain rule; slot 59 measured the moved-content penalty |
| 7 | KDA state carry across articles | slot 10's (CPU proxy negative) |
| 8 | Joint revision-id / timestamp metadata | slot 09's |

Considered after reading, all dead before any job:
* **Per-page choice between two preprocessing variants.** The encoder would need two transformer passes (≥ 1.56 × 26.5
  h even batched). An oracle over separately trained models measures seed noise.
* **Census table as a joint statistical model.** Slot 74 bounds it at ≤ 0.15 MB by reading.
* **Intermediate-layer ("tuned lens") predictions as extra mixer inputs.** Zero bytes and ≈ 0.1 h per exit, but they
  are nested in the final layer: ≤ ~40 KB.
* **Article order chosen for link-context coverage.** Slot 09's family.

## 5. Next

Nothing on my list reaches 0.3 MB. If anyone revisits weight sharing, the measured anchors are:
* ρ = 1 costs +0.083 bits/token (T2, full scale, e28);
* free training from a tied start keeps ρ ≈ 0.29 (0.07 bits/weight), falling with size.

A soft-tie arm would have to beat the ρ² interpolation between these by ~5× to pay.
