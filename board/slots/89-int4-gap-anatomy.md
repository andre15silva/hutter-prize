# Slot 89 (fresh explorer, round 5, theme: the int4 gap) — anatomy of the int4 gap, then a targeted recovery

## Approach
The int4 gap (≈ 0.069 bits/token, ≈ 3.2 MB of S by the generic exchange rate) is known only as one number. Take it
apart exactly, on CPU, with the shipped int4 model, its QAT latent weights and its bf16 parent:
* **by weight**: swap one tensor (or one layer, one row block) at a time between int4 and its full-precision
  counterpart, on a fixed CPU slice, and attribute the gap;
* **by token and kind of text**: per-token CE(int4) − CE(bf16) on the same rows, split by token class (word codes,
  letters, digits, markup, separators), by page type, by position in window, by whether the bytes are a repeat of
  earlier text, and by how confident the CPU stack is on that row;
* **at the coder**: whether the gap sits on rows the coder already gets from its CPU models (then the 3.2 MB is
  overstated and the recovery target is smaller and different) or on novel material (then it is what slot 72 says).
Then choose a recovery aimed at where the gap actually is, at equal or smaller container bytes.

## What I deliberately do not assume
* That the gap is spread evenly over weights and tokens (the generic rate s = 0.73 may not apply to it).
* That "the int4 gap is the price of the container's bits" (slot 72): it was shown for one parent change (SAM), not
  shown as a rate-distortion bound. I will compare the gap with the gap of a weight-noise channel of the same rate.
* That "quantiser changes lose after retraining" means every change of *what is quantised, where* loses; the closed
  tests changed the grid or its coding, at a global size term.
* That the bf16 parent is the right reference: part of the gap may be the QAT trajectory, not the rounding.

## Falsifying experiment (≤ 10 % of budget)
CPU slice (≈ 100–300 k tokens of the real stream) through the shipped int4 model and its bf16 parent; per-token CE
and per-tensor swap attribution. Kill line (logged before the run): if the gap is spread so that no group of tensors
holding ≤ 25 % of the container bytes, and no token class or page type holding ≤ 25 % of the tokens, carries ≥ 50 % of
the gap, no targeted recovery can reach 0.3 MB and the family is dead; I then move to the list below.

## Untried families (pre-claim list, int4 theme)
1. Gap anatomy at the coder (this slot).
2. Zero-byte gauge equalisation before QAT (AWQ/DFQ style) — partly tested post-hoc by slot 48's relu² side test (worse); low prior.
3. Equal-slope bit allocation per tensor (per-tensor step / λ) at equal bytes — checks the single global λ.
4. QAT loss reweighted toward rows the coder passes on (overlaps 09; backup).
5. Repeat-vs-novel split of the gap (memorised text that repeats in enwik9 is covered by match/SEMCACHE).
6. RD audit: post-hoc 5/6-bit points and size-term sweep, gap vs a same-rate Gaussian channel: price of bits or QAT path?
7. Archive-side carrier for what int4 forgets: dead by arithmetic (text sent twice).

## Outcome (2026-12-08T15:30Z): closed, dead at the 0.3 MB bar
* Token side: the gap is a uniform ≈ 5 % relative loss (positions, documents, byte kinds), 98 % of it on novel text.
* RD audit: CE vs container bytes is near linear along the ±7 frontier and ±15 continues it; QAT ends 4× further from the
  parent than rounding. The gap is capacity priced per byte (slot 72's verdict, sharpened).
* Zero-byte levers on fixed codes: level tables bounded ≤ 0.002 bits/token; codes-fixed row-scale refit measured on the
  entry's engine at −0.00096 bits/token (≈ −43 KB). Write-up `docs/notes/89-int4-gap-anatomy.md`.
