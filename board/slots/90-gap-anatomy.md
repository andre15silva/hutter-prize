# Slot 90 (fresh explorer, round 5): anatomy of the int4 gap, and a zero-byte or low-rank way back

**Theme (owner):** the int4 gap (≈ 3.2 MB of S, slot 45).

## Approach
Take the gap apart before trying to close it, using exact arithmetic on the shipped weights, the bf16 parent and
the QAT checkpoints on CPU slices of the real token stream:
1. **Is it all weights?** Separate weight rounding from everything else in the int4 forward (activation / state /
   attention numerics, fake-quant of non-weight tensors, scale handling). A non-weight share is recoverable at zero
   container bytes.
2. **Where in the weights?** Tensor-by-tensor swaps (int4 ↔ latent / parent), and the activation-weighted spectrum
   of the rounding error per matrix (does a low-rank part carry it?).
3. **Where in the text?** Per-token gap by token class, by position in the document, first occurrence vs repeated
   material (≥ 32-byte match earlier in the stream), and by how confident the CPU side is. This prices the gap at
   the coder (a gap on repeats passes through at low s), which moves every int4 ceiling.
4. **Recovery, only from what 1–3 show:** zero-byte numerics if (1) finds a share; otherwise a low-rank fp/int8
   correction of the rounding error at equal container bytes (LQER-style, error-subspace, not a width change), which
   no closed family tested.

## What I deliberately do not assume
* That the 3.2 MB is all weight rounding (it is a bf16-vs-int4 forward difference, not a weight-only measurement).
* That the gap is worth s = 0.73 at the coder: it may sit on material the CPU models already predict.
* That rounding error after QAT is white noise (slot 72's "price of the container's bits" assumes the int4
  grid is used near its rate-distortion limit; an error with structure is not at that limit).
* That "quantiser changes lose after retraining" applies to additions that leave the int4 grid untouched.

## Falsifying experiment (first, ≤ 10 % of budget)
CPU eval of the shipped int4 model and its bf16 parent on a ~1 M-token slice, per token, plus the int4 weights
with full-precision everything-else. Kill line (pre-registered in board/log.md before the run):
if the non-weight share is < 0.0065 bits/token **and** the activation-weighted rounding error of the shipped
matrices puts < 20 % of its energy in the top-r directions for an r whose bytes fit 0.3 MB, the recovery half dies
and the slot reports the anatomy only.

## Untried-families list (private list, one line each)
1. Non-weight numerics inside the int4 forward (zero bytes; ceiling up to the full gap if present).
2. Coder-level value of the gap (premise check; diagnostic, moves all int4 ceilings).
3. Tensor-level anatomy (swap ablations; recovery only if beyond slot 46's tensors).
4. Low-rank correction of the rounding error at equal bytes (ceiling 0.1–0.5 MB if the error spectrum decays).
5. Gap by text kind → QAT data reweighting (≤ 0.3 MB; borders on 91/92's training theme).
6. Zero-byte bin-conditional-mean reconstruction (dead by reading via 35 unless retrained → codebook, closed).
7. Run time buying precision via a second zero-byte dequantisation mixed in (≤ 53's −0.039 %).
8. First-occurrence vs repeat split of the gap (the repeat part is recoverable by SEMCACHE / CPU for free).

## Scope after the collision with slot 89 (2026-12-08T11:30Z)
Slot 89 claimed the same theme minutes later and, as the lower slot, keeps the anatomy (tensors, tokens, coder price,
RD audit). Slot 90 narrows to: (a) the non-weight share (dead by reading: slots 04 H3 and 45 M3a), and (b) **continuous
corrections on top of frozen int4 codes** — is the int4 point locally improvable (full-rank local Newton gain on the
real data), and do low-rank fp adapters, row scales or column scales buy ≥ 0.3 MB at their bytes. Kill lines in
board/log.md (2026-12-08T11:30Z).
