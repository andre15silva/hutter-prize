# Slot 08 (fresh explorer): transformer kernel efficiency (integer arithmetic, batch-invariant, speculative batching)

**Approach.** The transformer's 26.5 h is a property of the inference kernel, not of the model. Measure how far the
shipped kernel is from what one core can do on the same weights (achieved ops/s vs. peak), then build faster
kernels: integer (int8/int4 x int8, exact int32 accumulation) matrix-vector products, and, because integer kernels are
batch-invariant, speculative batching of tokens whose continuation is predicted by a long match (verify on decode,
identical probabilities, so zero loss in bits). Freed hours are worth 85-150 KB/h at the measured margin.

**What I deliberately do not assume.**
* That the float arithmetic of the shipped kernel must be kept (only that comp and decomp agree bit-exactly).
* That inference must be one token at a time in the decoder.
* That the shipped kernel is near the hardware limit.
* That the bits/token cost of changing activation precision is zero (it is measured, not assumed).

**Falsifying experiment.** (1) Per-token time and op count of the shipped kernel on a slice, compared with a
microbenchmark of an integer kernel of the same shapes on the same core. If the shipped kernel is already within
~1.3x of a reachable bound, the family is dead. (2) bits/token change from integer activations on a slice.

**Untried families (mine, in order).** computed content (numbers that are exact functions of earlier numbers:
census density, unit conversions); program-code size (bootstrap-compress the ~298 KB non-weight part, counted twice);
conditional computation (skip the transformer inside long exact repeats); compute-for-parameters (weight-tied/looped
layers); larger-vocab tokenizer (fewer tokens); warm-start shipped mixer/APM states; article reordering.
