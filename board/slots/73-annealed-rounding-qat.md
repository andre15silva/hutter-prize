# Slot 73 (fresh explorer): annealed-noise rounding inside QAT (same int4 grid, same container)

## Approach
The int4 rounding loss (≈ 0.069 bits/token, ≈ 3.2 MB of S) is the largest measured gap. Because the training set is
the test set, the QAT objective (in-sample CE + λ·weight bytes) already *is* the true objective, so the only levers
at fixed bytes are a better model class per byte (quantiser / grid / structure: all tried, all lost) or **a better
point of the same objective**. This slot changes only the path by which QAT finds the int4 codes: replace hard
straight-through rounding by pseudo-quantisation noise (uniform noise of one grid step, DiffQ / NIPQ style) that is
annealed to hard rounding over QAT. Grid, scales, size term, container format, inference kernel: unchanged.

Differs from failed attempts: no grid, codebook, lattice, precision or coding change (23, 35, 46, 48, 51, 60, 65,
66); from 40: not an end-of-QAT patch of oscillation but a different gradient estimator for the whole QAT; from 72:
72 shapes the bf16 parent before QAT, this leaves the parent unchanged and changes QAT.

## What I deliberately do not assume
* That STE QAT finds a near-optimal int4 point (the "fitted to its own codes" observation of slot 35 says the net
  adapts to round-to-nearest, not that the point is good).
* That the gap is irreducible because memorised detail "cannot fit" in int4 (that is the bf16-vs-int4 frontier
  claim; it has not been tested against a different optimiser at equal bytes).
* That a gain seen on a short QAT run persists (compare at matched, full-length QAT on two rungs).

## Falsifying experiment (≤ 5 GPU-h)
One ladder rung (slot 33), one trained bf16 parent, two QAT arms of equal length and equal size-term λ: STE control
vs annealed-noise arm. Metric: strict int4 CE and the container bytes (size proxy). Kill line (written in
board/log.md before running): if the annealed arm is not better than control by ≥ 10 % of that rung's bf16–int4 gap
at matched bytes, the family is dead. If it passes, repeat on a second rung before asking for more.

## Untried families (my list; ceilings in docs/notes/73-*.md once written)
* G2 epoch allocation: extra epochs inside QAT instead of the bf16 parent (≈ 0.3 MB if QAT epochs keep ~100 %).
* G3 activation-weighted low-rank higher-precision residual trained in QAT (≤ 5 % of bytes; only if residual is low-rank).
* G4 document-addressed memory (per-article latents; slot 17 suggests < 0.3 MB).
* R1 weight-view self-ensemble (dropout/dither masks) on the last layers, bought with freed hours (≈ 0.1–0.3 MB).
* P1 gap-targeted phrase dictionary: strings where int4 loses most vs bf16 moved into the lossless dictionary.
* P2 network-only lower-entropy view of numbers/dates (likely 10/27).

## Status
* 2026-11-26T07:25Z **killed at the pre-registered line** (job 18483871, k40 c128, 1.36 GPU-h): best arm qn0 (Quant-Noise,
  float share 1 → 0 over the first 60 % of QAT) −0.00109 bits/token = 3.2 % of the rung's int4 gap (needed 10 %), −0.47 %
  container bytes; PQN noise 0. Run-to-run noise 0.00043. k20 replication (job 18484225): qn0 −0.00047 (1.2 % of gap), −0.48 % bytes ⇒ real but sub-bar add-on, ≈ −70 KB at full size. Slot closed.
* Other families on my list: G2 dead by reading (slot 04: QAT length saturated), G3 dead by arithmetic, P1 weak by reading
  (slot 45: gap spread over all classes), G4 < 0.3 MB (slot 17), R1 see docs/notes/73-annealed-rounding-qat.md.
