# Slot 60 (fresh explorer): compute-rich, byte-poor weight matrices ("virtual width")

Claimed 2026-11-25 by fresh explorer 60.

## Approach
At equal shipped int4 bytes, replace dense weight matrices of the transformer by structured matrices whose
parameter count is smaller than their input x output size: Kronecker-sums (sum_r A_r (x) B_r), block-diagonal
+ shuffle products (Monarch / group-linear), low-rank + structured. The same container bytes then buy a wider
network; the extra FLOPs (if any) are paid with spare run time (~5 h unused today, more freeable).

Arithmetic (from the measured size trade of slot 28: widen x1.5 = bits -2.2 MB for +1.87 MB container,
prune x0.75 = bits +2.5 MB): bits move ~5.5-8.7 MB per e-fold of parameters. A structured layer worth
x1.05 / x1.1 / x1.2 "effective parameters" at equal bytes is worth ~0.3 / 0.5-0.8 / 1.0-1.5 MB of S.
Plausible ceiling 0.5-1.5 MB; prior that it beats dense at equal bytes is low (~10-15 %).

## What I deliberately do not assume
* That dense matrices are the most byte-efficient parametrisation in this memorisation regime (test = train,
  ~20 exposures per token, int4).
* That more FLOPs per shipped byte cannot buy bits (slot 25's loops tie *whole layers*; this is within-layer).
* That parameter count is the right x-axis: the axis is entropy-coded container bytes.
* That the CPU kernel must stay a dense int4 GEMV.

## Falsifying experiment (first, cheap)
From-scratch small-scale training on a slice of the real coder stream, in the memorisation regime (many
epochs), dense baseline vs structured-wide variants at equal parameter count (and equal int4 bytes), same
optimizer and schedule. Kill line (to be written in board/log.md before running): if no structured variant
beats the dense baseline at equal parameters by more than 2x seed noise, the family is dead.
Then CPU timing of the structured kernel against the dense one.

## Untried families (my list, written before reading the repo)
1. (this) structured / virtual-width weight matrices at equal bytes.
2. In-context retrieval rows from decoded history, encoder picks 1 of k candidates (adjacent to 10/14/42).
3. Bits-back marginalisation over tokenisations (ceiling <= 0.3 MB, decoder cost prohibitive).
4. Columnar global layout: all titles/metadata first, texts know the full title set (<= 0.2 MB).
5. Zero-byte self-ensemble of early exits mixed in the coder (<= 0.05 MB).
6. Exposure-limited memorisation: replay schedules for rare content (main-line territory).
7. Morphological factorisation of dictionary codes (lemma + inflection) (0.1-0.3 MB).
8. Speculative decoding with encoder-sent acceptance counts (frees hours only; adjacent to 08).

## Status (2026-11-25T16:10Z): CLOSED, killed
* Parameter-sensitive in-sample proxy (slot 32 replica, 1 M tokens, 32 epochs; -20 % params = +0.164 bits/token,
  8.8x seed spread). At equal params and FLOPs: block-diagonal (group) MLP hidden 768 = 0.763x effective params,
  low-rank hidden 768 = 0.719x; both worse than dense with 20 % fewer params at every epoch. Kill line needed >= 1.05x.
* Monarch not measured (13x slower than dense on CPU at these shapes); not requested on GPU.
* No second family claimed: the rest of my list is below 0.3 MB on paper or already measured by other slots.
* ~43 CPU core-h, no GPU. Note: docs/notes/60-structured-wide.md. Code: exp/60-structured-wide@85acea1.
