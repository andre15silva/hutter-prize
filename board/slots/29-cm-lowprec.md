# Slot 29 (fresh explorer, 2026-11-23): reduced-precision arithmetic in the CM's online learners

**Approach.** About 22.9 h of the leader's run time is CPU-side modelling, and part of it is online-trained neural
machinery (the bit-level LSTM, the mixer networks, SSE/APM stages) that learns at every coded bit. Slot 15 asked
whether that code can be made faster *without changing one output bit* (no). This slot drops bit-exactness: the
compressor and decompressor only need to agree with each other, so the learners can run in a cheaper, deterministic
number format (int16 fixed point / bf16 or fp16 storage with fp32 accumulate, narrower SIMD lanes, cheaper
nonlinearities) as long as the bits lost are smaller than what the freed hours buy (85-150 KB/h at the margin, or a
wider learner at the same time).

**What I deliberately do not assume.**
* That the online learners need fp32 to learn (8-16-bit online learning is routine in PAQ-family mixers).
* That the CM side is memory-bound rather than arithmetic-bound (measured, not assumed).
* That the time profile's component split is right at the kernel level (I re-profile).
* That a freed hour is worth the quoted rate: I report hours freed and bits lost separately, and convert with the
  low end (83 KB/h) only.

**Falsifying experiment.** (1) Profile the leader binary on a slice: share of cycles in floating-point learner
kernels (LSTM forward/backward, mixer dot products/updates). If that share is < 15 % of total run time (< ~7 h), the
family's ceiling is < ~0.3 MB and it is dead. (2) If alive: a reduced-precision variant of the largest kernel, timed on
the same slice, plus an L1 prefix run for the bits it loses.

**Untried families (my list).** SMT siblings of the one core (rules question first; decoder is serial per token, so
only intra-step splitting of CM models across two hardware threads); recurrent / state-space layers replacing part
of the softmax attention (constant per-token cost); mixture-of-experts FFN at fixed parameter bytes (fewer FLOPs per
token; must lose < ~0.0018 bits/token per freed hour); single-thread software pipelining of CM cache misses under
transformer matmuls.

## Status 2026-11-22T23:50Z: first family dead on its kill line; switched
* Reduced-precision CM learners: dead without compute (float learner kernels 6.35 h = 12.9 % < 15 %; fxcm mixers are
  already int16 AVX2; BITLSTM is frozen bf16). SMT: dead by the judging rules (`--cpus 1` CFS quota on wall clock).
* **Family 2 (from my list: conditional width): predicted MLP up projection.** The up projection is dense (6.9 h) while
  13.6 % of its 1,024 relu² codes are non-zero. Not assumed: that exact (bit-identical) pruning bounds are useless;
  that a cheap predictor exists; that lost small codes cost no bits (engine replay measures it).
  Branch `exp/29-cond-up`, worktree `$HP_WORK/wt/29`, code `harness/explore29/`.

## Status 2026-11-23T00:50Z: retired (negative)
Conditional MLP up projection: exact bounds need 96.9 % of MACs; low-rank predictors miss 14-29 % of active units; the
partial-dims predictor costs only +0.00011 bits/token (≈ −5 KB) at MAC fraction 0.78 (≤ 1.5 h ideal; jobs 18423234,
18423256), but the realisable saving after kernel efficiency is ~0 and freed hours are not credited. Details:
docs/notes/29-cm-lowprec.md.
