# Slot 48 — cheaper coding of the int4 weights at equal function

_2026-11-25. Code: branch `exp/48-weight-coding` (worktree `$HP_WORK/wt/48`), `harness/slot48/`. Runs:
`$HP_RUNS/48-wcode/`. Ideas 1, 2 and 4 of `docs/notes/41-litreview/weightcoding.md` §(b), cheapest first. Pre-registrations
and every job id are in board/log.md (slot 48 entries of 2026-11-25). GPU 5.47 GPU-h, CPU 4.8 core-h (account 2026-259)._

## Answer

| test | measured | ΔS | verdict vs kill line |
|---|---|---|---|
| 1. transform coding (KLT/DCT per matrix) | net −1.64 … −1.70 b/w; cross-validated gain ≤ 0.026 b/w | none (worse) | **killed** (line: net < 0.05 b/w) |
| 2. 8-state dependent quantisation vs scalar, PTQ on parent2 | dq8 − ECSQ = −0.41 / −0.15 / −0.08 / −0.04 bits/token at 3.00 / 3.20 / 3.29 / 3.33 MB | PTQ only; no deployable model | **passes** the PTQ line (≥ 0.003) by 15–130×; QAT ladder proposed, not run |
| side: relu² gauge (free per-column steps in mlp.down) | +0.009 … +0.10 bits/token worse at equal bytes | none (worse) | **killed** |
| 3. bits-back coding of near-tie codes, p2l2x20 | 15.6 k flips: +0.0005 measured vs −0.0008 predicted; 158 k: +0.113; whole soft set: +8.45 | ≥ +26 KB of S even with free signalling (s 0.765; +18 at 0.5) | **killed** on both lines |

**Stacking with slot 46.** Nothing here changes the precision map. If the dq8 QAT ladder passes, DQ composes with any
per-tensor alphabet (±3 rows: Q0 = {0, ±2}, Q1 = {0, ±1, ±3}), and the main weakness measured here (DQ halves the
usable range inside ±7) disappears with ±15 rows, so DQ and slot 46's wide-alphabet engine path belong together.

## 1. Transform-coding audit (idea 4) — KILLED

`tc_audit.py` (jobs 18466409, 18466435; < 1 core-minute), output `tc_audit2.json`. All 155 int4 matrices of p2l2x20 (the
deployed codes q, i.e. rows already divided by their step) and of the bf16 parent2 (rows divided by their RMS). A
transform can mix the inputs inside a row (samples = rows) or the output channels (samples = columns); a side is
measured where there are at least as many samples as dimensions (61 % of the weights per side). Gains are
0.5·log2 of a variance ratio, in bits per weight:

* **AM/GM** of the covariance eigenvalues (the review's definition; fixed-rate view, generous);
* **GM(diag)/GM(eig)**, the real gain of a KLT over one uniform step per row with entropy coding;
* the same on a **shuffled** copy (i.i.d. entries; the sample-covariance spread alone);
* a **2-fold cross-validated** KLT (fit on half the samples, measured on the other half);
* a fixed **DCT-II** (no basis to store).

Net = gain − 0.10 b/w (Gaussianisation) − basis (8 bits × d(d−1)/2 per tensor). Weighted means:

| model / side | AM/GM | shuffled null | excess over null | cv | DCT | basis | **net** |
|---|---:|---:|---:|---:|---:|---:|---:|
| p2l2x20, mix inputs | 0.399 | 0.324 | 0.075 | 0.020 | 0.005 | 2.00 | **−1.70** |
| p2l2x20, mix outputs | 0.412 | 0.321 | 0.091 | 0.012 | −0.011 | 1.99 | **−1.68** |
| parent2, mix inputs | 0.437 | 0.323 | 0.114 | 0.026 | 0.008 | 2.00 | **−1.66** |
| parent2, mix outputs | 0.448 | 0.321 | 0.127 | 0.023 | −0.011 | 1.99 | **−1.64** |

The best single tensor is parent2's `embedding.last_table` (+0.008 in-sample, −0.07 cross-validated). **Kill line
(net < 0.05 b/w): killed on every tensor.** About 80 % of the in-sample gain is the spread of a sample covariance of
i.i.d. data; what is left (cv ≤ 0.026 b/w) is a tenth of the Gaussianisation penalty alone. This confirms slot 03
(codes locally i.i.d.) at the global, low-rank scale that slot 03's context test could not see.

**What the metric says (recorded, not part of the kill).** Weighted by slot 31's K-FAC input covariance A (148 layers),
the optimal transform would save **1.46 b/w** at 3 b/w (Gaussian reverse water-filling; 0.59 on mlp.up, 2.46 on mlp.down,
1.2–1.3 on the attention projections). The weights are not correlated, but the *inputs* are strongly anisotropic. That
gain is not reachable at equal function with int4 kernels: the codes would live in a rotated basis, and every layer
input would need a float d×d transform at run time (an estimated +10–20 h at all 192-wide sites; the brief allows
< 1 s). Per-input-column steps alone (diagonal of A, high rate) would be worth 0.118 b/w; see the gauge test in §2.

## 2. Dependent (trellis) quantisation vs scalar ECSQ, PTQ on parent2 (idea 1) — PASSES the PTQ screen

**Method** (`dq48.py`, `qeval48.py`, `ptq_report.py`). The bf16 parent2 is quantised post hoc; every int4 tensor
keeps integer levels in [−7, 7] on a per-row bf16 step D = α × (per-row MSE step), so the kernels and the container's
value range are unchanged and decoding is a state machine (no run-time cost).
* **ECSQ:** each weight takes the level minimising f·(w − L·D)² + λ·bits; symbol = the level (15 values).
* **DQ** (as VVC/NNC): two quantisers Q0 = {0, ±2, ±4, ±6} and Q1 = {0, ±1, ±3, ±5, ±7} (index k → 2k or 2k − sgn k),
  a state machine driven by the parity of k picks the next weight's quantiser along the row; Viterbi per row; symbol =
  k coded in the context of the state. dq4 = the VVC 4-state table; dq8 = the best of 56 recursive 8-state machines on
  a Laplacian source (`dq8_design.json`: next = ((p ⊕ h(s)) << 2) | (s >> 1), h = bits {0,1}, quantiser = bits {1,2}).
  dq8m = the same with plain MSE inside each row.
* f = slot 31's K-FAC diagonal (p2l2x20, 1.01 M tokens) with a 10⁻³·mean floor; the 7 lookup tables are RTN in every arm.
* **Bytes** = adaptive Krichevsky–Trofimov code length per (tensor, context), context = tensor (ECSQ) or (tensor, state)
  (DQ), model cost included. Calibration: on p2l2x20's codes this model gives 3,413,806 B against the real NP2 coder's
  3,406,817 B of symbols (+0.2 %; slot 03 found the same for the shipped codes).
* **CE:** qeval48 (slot 45's evaluator + a weight-override key) on s33-k40 stride 2 (6.29 M scored tokens), activations
  float as in slot 45's PTQ split. Controls reproduce slot 45: float 1.347193, RTN 1.594341 (slot 45: 1.594338).

**Results** (jobs 18466685, 18466774; 0.37 GPU-h). The full table is in `$HP_RUNS/48-wcode/ptq/report.json`.

| variant | α | λ | bytes | bits/token | odd levels | zeros | ±7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ecsq (RTN) | 1.0 | 0 | 4,133,353 | 1.5943 | 0.507 | 0.137 | 0.029 |
| ecsq | 1.5 | 0 | 3,513,712 | 1.9201 | 0.504 | 0.203 | 0.001 |
| ecsq | 1.75 | 0 | 3,263,734 | 2.1202 | 0.496 | 0.235 | 0.001 |
| ecsq | 2.0 | 0 | 3,054,546 | 2.5856 | 0.499 | 0.267 | 0.001 |
| ecsq | 2.25 | 0 | 2,866,842 | 3.0725 | 0.502 | 0.298 | 0.001 |
| ecsq, K-FAC RDO | 1.0 | 32 | 3,607,947 | 2.5054 | 0.347 | 0.312 | 0.026 |
| dq8 | 0.8 | 0 | 3,375,385 | 2.1280 | 0.487 | 0.148 | 0.080 |
| dq8 | 0.85 | 0 | 3,335,357 | 2.0266 | 0.479 | 0.156 | 0.063 |
| dq8 | 0.9 | 0 | 3,289,127 | 2.0197 | 0.473 | 0.164 | 0.050 |
| dq8 | 1.0 | 0 | 3,185,631 | 2.1267 | 0.462 | 0.180 | 0.029 |
| dq8 | 1.1 | 0 | 3,074,786 | 2.2123 | 0.454 | 0.196 | 0.016 |
| dq8 | 1.2 | 0 | 2,963,202 | 2.3735 | 0.448 | 0.212 | 0.008 |
| dq8m | 0.85 | 0 | 3,333,974 | 2.0199 | 0.480 | 0.155 | 0.064 |
| dq4 | 0.9 | 0 | 3,285,714 | 2.0330 | 0.468 | 0.167 | 0.049 |

At equal bytes (linear interpolation on each scheme's frontier):

| bytes | ECSQ | dq8 | **dq8 − ECSQ** |
|---:|---:|---:|---:|
| 3.00 M | 2.727 | 2.320 | **−0.41** |
| 3.10 M | 2.485 | 2.193 | **−0.29** |
| 3.20 M | 2.262 | 2.112 | **−0.15** |
| 3.29 M | 2.100 | 2.020 | **−0.08** |
| 3.33 M (dq8m) | 2.064 | 2.020 | **−0.04** |

* **Kill line (DQ < 0.003 bits/token better at equal bytes): passed, by 15–130×.** dq8 beats dq4 by 0.01–0.25.
* **The advantage shrinks with rate and stops at ≈ 3.35 MB.** With 15 levels, DQ at a given rate has half the range
  of ECSQ; below α ≈ 0.85 clipping dominates (dq8 α 0.8 is worse than α 0.85 at more bytes). p2l2x20's symbols take
  3.41 MB, so in PTQ terms the QAT operating point sits just above DQ's reach. With a ±15 alphabet (slot 46's engine
  path) the range handicap disappears.
* Odd levels: DQ 0.45–0.48 of all codes, ECSQ 0.50; PTQ never empties them, so the "refill" clause can only be
  tested in QAT.
* **The K-FAC diagonal is no guide for zeroing:** ECSQ with λ = 32 saves 13 % of the bytes of RTN for +0.91
  bits/token (it predicts ×1.9 of RTN's loss; the measurement is ×4.7). Same lesson as slot 03's magnitude zeroing.
* PTQ losses here are 0.7 bits/token above float; QAT closes ~90 % of that, and slots 23/46 retained 0–28 % of a
  PTQ gain after QAT (slot 23's D4: a PTQ gain became +550 KB). The PTQ pass says only that the trellis is worth a
  QAT test.

**Side test, relu² gauge — killed.** relu² makes (up row j × c, down column j ÷ c²) the same function, and up's row
step absorbs c, so the gauge can re-allocate mlp.down's per-column precision at zero bytes (the audit's 0.20 b/w
high-rate bound). Equalising the K-FAC column weights (c clipped to [½, 2]) is **worse** at equal bytes: ecsqg +0.009
(3.60 MB), +0.067 (3.31 MB); dq8g +0.10 (3.02 MB). Rescaled columns change each row's maximum, and the ±7 per-row
range again dominates the high-rate picture.

### Proposal (not run): a ladder QAT of dq8, ≈ 1 GPU-h
* **Fake quantiser:** follow slot 23's `lattice_fq.py`. The forward maps each row to s·L, with L from a batched GPU
  Viterbi of the 8-state machine on w/s (tensors grouped by d_in, so ≈ 5 sequential scans of ≤ 1,024 steps per
  optimiser step; an estimated +0.3–1 s per step before a fused kernel). Cost = MSE + λ·(state-context bits), with
  per-state tables refreshed from the chosen indices every N steps. The backward is LSQ/STE as upstream's
  PerRowQuantize. Size term: upstream's C1 proxy evaluated on the DQ indices with the state tables.
* **Arms:** one ladder rung (slot 33's k10, 966 k parameters), short QAT from its bf16 parent; scalar QAT (upstream)
  at 2 λ values vs dq8 at 2 λ values. Bytes from `dq48.kt_bits` with state contexts (the scalar arms also through the
  real NP2 writer), strict CE on the rung's evaluation set.
* **Kill:** at equal CE, DQ saves < 0.043 b/w (≡ 100 KB of S at full scale), or DQ's odd-level share rises above the
  scalar arm's with no rate gain (slot 23's D4 failure).
* **Combination with slot 46:** DQ works for any per-tensor alphabet (±3: Q0 = {0, ±2}, Q1 = {0, ±1, ±3}). The range
  handicap measured here argues for pairing DQ with ±15 rows: then DQ has ECSQ ±7's range at about its rate.

## 3. Bits-back (free-energy) coding of near-tie codes (idea 2) — KILLED

**Gradient.** `grad48.py` takes the exact gradient of the summed package loss with respect to the deployed weights
q·s of p2l2x20 over the whole package (job 18466661, 2 A100, 1:56:34 = 3.89 GPU-h). The weight quantisers are bypassed at
the dequantised values and the int8 activation quantisers stay on (their gradient is the STE one). The pass reproduces
p2l2x20's strict 1.4137141 bits/token exactly. It keeps the gradient of all micro-batch groups and of the groups ≡ 0 mod 4,
which is exactly the slice that a stride-4 evaluation scores (122,097,592 tokens).

**Code distribution** (`bb48.py`). Per weight, the alternatives are k ∈ q ± {1, 2}. The model is:
* ΔL_k = g·δ + ½·F·δ², with g the selection gradient (all groups minus the measured slice, rescaled) and F slot 31's
  K-FAC diagonal;
* R_k from the per-tensor table of the p2l2x20 codes;
* c_k = 2R_k + 0.765·ΔL_k, and r_k ∝ p_k·2^(−0.765·ΔL_k/2), which minimises 2·KL(r‖p) + σ·E_r[ΔL].

The soft set (H(r) > 0.1 bit) is 2,656,388 weights (29 %), and the predicted free-energy gain on it is **208 KB of S**
before any overhead.

**Flip test** (job 18468298, 0.96 GPU-h; V2/V3 of the pre-registration dropped, two subset arms added, logged before
the measurement):

| arm | codes changed | predicted Δ bits/token (diag / Kronecker K-FAC) | measured Δ | ratio |
|---|---:|---:|---:|---:|
| V4f01: r-samples on a random 1 % of the soft set | 15,651 | −0.00078 / −0.00074 | **+0.00050** | wrong sign |
| V4f10: random 10 % of the soft set | 157,727 | −0.0078 / −0.0037 | **+0.113** | wrong sign |
| V4: whole soft set, others kept (pre-registered) | 1,574,619 | −0.078 / +0.33 | **+8.45** | 26× Kronecker |
| V1: deterministic argmin c_k (full-gradient Newton re-rounding) | 5,287,710 | −1.33 / +15.3 | **+10.69** | 0.7× Kronecker |

* **Kill line "measured flip cost > 2× predicted": killed at every scale.** Even 15.6 k flips (0.17 % of the weights),
  where diagonal and Kronecker predictions agree, go the wrong way.
* **Kill line "net saving < 60 KB of S": killed.**
  * The decoder has to know which codes are soft, because r depends on data gradients it does not have.
  * Signalling the set costs 1.89 MB of S (indicator per (tensor, q)). REC over every weight at the review's
    optimistic 5 % costs ≈ 340 KB.
  * Both exceed the 208 KB the model promises, and the measured data cost of the flips is positive anyway: +26 KB of S
    for V4f01 with signalling counted as free.
* **Slot 35's open question answered:** re-rounding toward the full-data Newton target (V1) destroys the model
  (+10.7 bits/token). At p2l2x20 neither the exact gradient (through the activation-quantiser STE) nor K-FAC curvature
  predicts the effect of a one-step code change. The codes are co-adapted far beyond the quadratic model.
* The step used 5.1 GPU-h, 0.1 over its line, because of the two smoke tests (the first one ran out of memory without
  activation checkpointing).

## What is left
* **Only the dq8 QAT ladder** (§2 proposal, ≈ 1 GPU-h). PTQ says the trellis beats scalar quantisation at equal bytes
  below ≈ 3.3 MB. The risks are QAT erasing the gain (slot 23's D4), DQ's halved range at p2l2x20's 3.41 MB, and the GPU
  Viterbi's step time. Worth trying with ±15 rows if slot 46's engine path ships.
* Do not reopen: transform coding with int4 kernels, gauge re-allocation inside ±7, bits-back / soft coding or
  gradient-guided re-rounding of the QAT codes, and K-FAC-weighted RDO zeroing (ECSQ λ 32: +0.91 bits/token in PTQ).
* Reusable tools: `qeval48.py` (evaluate any weight file over parent2 or p2l2x20, 20 s per variant on s33-k40), `grad48.py`
  (exact full-package gradient, 3.9 GPU-h; `$HP_RUNS/48-wcode/grad-full/grad.pt` holds it for p2l2x20), `dq48.py`
  (ECSQ / DQ quantisers, KT rate model calibrated to NP2 within 0.2 %).
