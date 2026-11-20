# Slot 23 (fresh explorer): non-scalar weight codes (vector / lattice / trellis quantisation of the transformer)

**Approach.** The shipped transformer stores every weight as a scalar on a per-tensor/per-row int4 grid. A code that
quantises *groups* of weights jointly (k-means / product codebooks, E8-type lattices, trellis-coded quantisation),
with an entropy-coded index stream and a decoder that dequantises once at load time (zero run-time cost), can reach a
lower distortion at the same container bytes, or the same distortion at fewer bytes. Bytes saved in the container
count twice in S; distortion saved converts at ~0.57 MB per 0.01 bits/token.

**What I deliberately do not assume.**
* that a per-element scalar grid (whatever its step, clipping, or rounding) is the right code for these weights;
* that the classical high-rate bound (VQ gains <= ~0.25 bit/weight over entropy-coded scalar) is what applies at our
  rate and with these weight distributions (heavy tails, per-row scales, correlated rows): it is measured;
* that plain MSE is the right distortion (a Fisher/Hessian-weighted error may rank codes differently);
* that the gain survives the transformer-to-mixture conversion (it is measured, not assumed).

**Falsifying experiment.** On the real weights (the full-precision parent of the shipped model, or the shipped
dequantised weights as the source when no parent exists): exact rate (entropy-coded bytes) vs distortion
(MSE and Fisher-weighted) curves for (a) the shipped scalar scheme, (b) entropy-coded scalar at the same distortion,
(c) 2/4/8-dim VQ and lattice codes. Then bits/token on a fixed slice (CPU evaluator) for the best code vs shipped at
equal bytes. Dead if the equal-distortion byte saving is < ~100 KB of container (~200 KB of S) and the equal-bytes
bits/token gain is < 0.002.

**Untried families (my list, one line each).**
1. Integer inference engine (W4/W8 x A8, int8 KV) to free decoder hours: 1.1-2.4 MB (taken by 08).
2. Tree softmax aligned with the coder's binary decomposition: 0.4-1.5 MB (taken by 22).
3. Non-scalar weight codes (this slot): 0.2-3 MB.
4. Patch/hierarchical transformer (global model once per k tokens, small local model per token): 1-3 MB, GPU.
5. Compressor trains the weights itself so they ship once: 3.74 MB ceiling, dead by FLOP count (~4e17 vs ~1e16).
6. Global black-box retuning of CM/mixer/SSE constants on L1 slices: 90-270 KB.
7. Tokenizer optimised for coded bits + time (fewer tokens per byte): 0.5-1.5 MB, GPU retrain.
8. Approximate memoisation of transformer outputs on exact repeats: adjacent to 18.
9. Distillation from a large overfit GPU teacher into the shipped student: 0.5-2 MB, adjacent to 04.
