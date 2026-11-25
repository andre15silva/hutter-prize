# Slot 51 — low-bit wide transformer paid for in run time (fresh explorer)

Claimed 2026-11-25 10:20 UTC.

## Approach
Trade bits per weight for more weights at equal container bytes, and pay the extra parameters' run time with a
low-bit CPU kernel that is faster per weight than the shipped int4 one. Ternary (1.58 bit, entropy-coded ~1.3–1.5)
or 2-bit codes give 2–3× the parameters for the same 3.74 MB. The open questions are (1) whether a ternary/2-bit
lookup-table (T-MAC / bitnet.cpp style) GEMV is fast enough per weight on one x86 core that 2–3× the weights fit
in the hours, and (2) whether the low-bit penalty at equal parameters is smaller than what 2–3× parameters buys.

Arithmetic (before reading the main line): slot 28's widen ×1.5 at int4 was +2.15 MB net with +3.74 MB of bytes, so
×1.5 params bought ≈ 1.6 MB of coded bits. ×2.67 params at equal bytes would buy ≈ ln 2.67 / ln 1.5 × 1.6 ≈ 3.9 MB if
ternary matched int4 quality; a 2–6 % low-bit penalty at equal params costs 1.3–4 MB. Plausible net −2…+2 MB, upside
0.5–1.5 MB. Time is the hard constraint: the transformer already uses 26.5 h of 49.2 h.

## What I deliberately do not assume
* That int4 is the right operating point because it is what upstream ships.
* That the run-time budget is fixed: the kernel's cost per weight is a design variable.
* That the shipped int4 kernel is near the per-weight speed limit of the core.
* That "bigger loses" (slot 28) transfers to lower bits per weight.

## Falsifying experiments (cheapest first)
1. CPU microbenchmark (≤ 2 CPU-h): shipped int4 GEMV vs a ternary and a 2-bit LUT GEMV on the model's matrix shapes,
   one core, ns per weight. Kill line: low-bit kernel < 1.8× faster per weight than the shipped int4 path ⇒ 2.5× params
   needs > 37 h of transformer time; the family is dead unless ≥ 10 h are freed elsewhere.
2. GPU (≤ 2 GPU-h): QAT of the current parent to ternary / 2-bit at equal parameters; bits/token gap vs int4.
   Kill line: gap larger than what ×(bytes ratio) params buys on the scaling ladder.

## Untried families (my list)
* Dictionary code assignment as a hierarchical-softmax tree optimised for the transformer (0.2–0.8 MB?).
* Self-ensemble of the shipped transformer over a second input view, run on hard regions with freed hours (0.3–0.6 MB?).
* CPU models fed an original-word view while the transformer sees codes (≤ 0.2 MB).
* Bits-back over tokenisation ambiguity (≤ 0.1 MB).
* Zero-byte cross-document topic model mixed in (≤ 0.2 MB).
* Routed half-size specialists per page type (theory says ≤ 0).

## Status (2026-11-25T13:00Z): CLOSED
* Ternary at equal N (s51t1): end-of-epoch-1 gap +0.60 bits/token at R = 3.84 ⇒ killed (line 0.46).
* Uniform ±3 at equal N (s51q3, to epoch 3): gap +0.066 at R = 1.365 ⇒ same price per byte as int4+λ; wide ±3
  ≈ −0.7 MB at p50 elasticity ⇒ closed. Note: docs/notes/51-lowbit-wide.md. ≈ 4.7 GPU-h, no CPU jobs.
* Remaining list all below the 0.3 MB bar on paper (self-ensemble measured dead by slot 53).
