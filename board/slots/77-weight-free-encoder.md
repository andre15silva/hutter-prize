# Slot 77 (fresh explorer): a weight-free encoder (decoder-side information / Slepian–Wolf coding)

**Claimed 2026-11-26.** Order note, for honesty: before writing this file I saw the slot *file names* (`ls board/slots`)
and, because `59-int-kernel.md` looked like my first pick, read slots 59, 63-asym-derive and 76. My first pick
(integer-arithmetic transformer decode as an hour supply) is slot 08's family, so it is withdrawn; this file is my
second pick from the list below, which was written in private scratch before any of that reading.

## Approach
S counts the container twice because `comp9` must run the transformer to drive the arithmetic coder. Distributed
source coding (Slepian–Wolf) says the encoder of X does not need the side information Y (here: the model's predictive
distributions) to reach rate H(X|Y); it needs only the rate. The encoder sends hash/syndrome bits of the text, and
the decoder, which holds the weights, searches for the most likely text consistent with them. If a practical scheme
came within ~0.06 bits/token of the arithmetic coder's rate, `comp9` would not need the container at all:
**ceiling 3.74 MB of S** (one copy of the weights), minus the rate gap × 487 M tokens.

The obstacle is not information but computation: for an autoregressive model the decoder's search is sequential
decoding, and Arıkan's guessing inequality (1996) ties bounded expected computation to the Rényi entropy of order 1/2
(the cutoff rate), not to the Shannon entropy. Language-model distributions are peaked with long tails, where H_1/2 can
be several times H. The family lives or dies on that gap, measured on the real distributions.

**Arithmetic for the kill line.** 3.74 MB / 487.3 M tokens = 0.0614 bits/token. A weight-free encoder must cost at most
0.0614 bits/token more than today's transformer rate (before mixing; the CPU models are weight-free and could still be
used by the encoder for any part coded by arithmetic coding) at ≤ ~1.1 transformer passes per token on average (the
decoder has ≈ 5 h of spare time; a pass costs 26.5 h).

## What I deliberately do not assume
* That `comp9` must be able to compute the decoder's probabilities (it needs a lossless guarantee, which can come from
  offline verification plus shipped corrections, not from simulating the decoder).
* That "weights count twice" is a law of the rules rather than a property of arithmetic coding.
* Conversely, that the textbook asymptotics (rate H with long blocks) say anything about what fits in one CPU core
  and 50 h: only measured guess-count tails on the real model do.

## Falsifying experiment (first, ≤ 10 % of budget, CPU or ≤ 0.5 GPU-h)
On a slice of the real coder stream with the shipped transformer: per-token Shannon entropy H, Rényi H_1/2, the
cross-entropy (actual code length), E[log2 rank of the true token], and the tail of the rank distribution. Then the best
per-token scheme I can construct whose rate the encoder can set without the weights (hash length from a weight-free
CPU-side estimate; decoder picks the most probable token in the received bin; block checksums with backtracking),
simulated exactly for rate and number of forward passes.
**Kill line:** the best scheme's rate exceeds the transformer's code length by > 0.0614 bits/token at ≤ 1.1
passes/token, and H_1/2 − (actual code length) > 0.0614 bits/token on the slice.

## Untried families (my list, written before reading the board; ceilings)
1. [run time] Integer-SIMD transformer decode as an hour supply (0.3–0.65 MB if a ≥ 30 KB/h buyer exists) — slot 08's.
2. [run time] Boosted small second network trained on the mixture loss with the frozen main model (needs > 2× its
   bytes; 53's equal-size independent model gives only −0.851 %) — dead by price.
3. [split] CPU models on the raw text, transformer on codes, code-level predictions marginalised onto raw bytes
   (≤ 0.3 MB; prior negative: the word transform was adopted because CMs do better on it).
4. [split] Numeric relations in page metadata (revid ↔ timestamp) — slot 09's family.
5. [split] Capacity reallocation: mask capacity-hungry classes out of the training loss (kept as input) — dead by
   18's numbers (masking costs ≥ 0.045 bits/row even on PPMd-confident rows vs ≈ 0.016 bits/row of freed capacity).
6. Program bytes outside the weights — slots 11/76.
7. Learned initial states for the coder's online learners — slot 37-cold-start.
8. Jointly trained per-document latent codes (≤ 0.2 MB; 17 measured the test-time version at ≈ 0).
9. [run time] Decoder-side retrieval second view (second pass with a retrieved earlier article as context) — near 53/54.
10. (this) weight-free encoder via decoder-side information: ceiling 3.74 MB, prior low (cutoff-rate barrier).

## Status 2026-11-26T13:40Z: closed, killed by exact measurement
Renyi H_1/2(p) − CE = +0.873 bits/token and the best weight-free per-token scheme costs CE + 1.96 (kill line +0.0615);
see `docs/notes/77-weight-free-encoder.md`. The rest of my list is below the bar by reading/arithmetic (same note).
