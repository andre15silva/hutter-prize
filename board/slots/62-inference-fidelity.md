# Slot 62 (fresh explorer): inference fidelity of the shipped transformer

**Approach.** Measure whether the transformer the coder actually runs (the C++ integer/float kernel inside comp9:
activation precision, accumulation order, approximations of exp/softmax/normalisation/SiLU, KDA recurrent-state
precision, attention-score scaling) computes the function the network was trained and is evaluated as. Any gap g
(bits/token, C++ kernel vs. a full-precision reference forward of the same int4 weights on the same rows) is worth
about g x 47 MB of S at the measured 0.77 pass-through. If it is >= 0.0064 bits/token (0.3 MB) and part of it can be
closed at no run-time cost (offline weight-equivalent rescaling absorbed into the shipped weights, activation-aware
QAT, better activation scales or lookup tables), that is the family's ceiling. If the gap is small, the family dies.

**What I deliberately do not assume.**
* That the C++ kernel and the trained graph compute the same distribution (that the measured 1.4051 bits/token is the
  network's own number rather than the kernel's).
* That activation/arithmetic precision choices in the leader's kernel were made for bits rather than for speed.
* That QAT saw the activation quantisation the kernel applies.

**Falsifying experiment (first, <= 10 % of budget, CPU only).** Run the shipped kernel and an fp32/fp64 reference of
the same int4 weights on the same 1-5 M rows of the coder stream; compare bits/token per row. Kill line: gap
< 0.002 bits/token (< 0.1 MB) on the slice, or the gap is already attributed by an earlier slot.

**Untried-families list (mine, written before reading the board).**
1. Inference fidelity gap (this slot).
2. Loss allocation / capacity diversion: mask unlearnable or CM-covered tokens in training (likely a variant of 09).
3. Compressor-trained, once-paid parameter block shipped only in the archive (variant of 12; needs >= 58 % of a
   GPU-trained gain by slot 28's slope).
4. Channel-simulation (relative-entropy) weight coding, rate = KL (variant of 23/48).
5. Program-content audit: non-weight bytes in both programs (~0.6 MB of S), <= 0.3 MB.
6. Online-trained second network on freed CPU hours (no shipped bytes) (run-time direction; overlaps 07/12/53).
7. Bits-back over tokenisation ambiguity (split direction; slot 11's 3 KB suggests tiny).
8. Generative warm start of the CPU models from the shipped transformer (<= 0.1 MB).
9. Skeleton-first global coding: titles/link graph before text (split direction; <= 0.1-0.2 MB).

## Status (2026-11-25T16:20Z): closed, killed by measurement
Engine vs GPU strict on identical rows +0.000066 bits/token; the coder's own transformer channel vs GPU strict
−0.00018 (slice A19, 1.9 M targets). Kill line was 0.002. The other families on the list above die on facts measured
by slots 09, 11, 12, 14, 23/35/48, 53/07 (table in `docs/notes/62-inference-fidelity.md`). No second family above the bar.
