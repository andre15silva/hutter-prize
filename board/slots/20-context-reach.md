# Slot 20 (fresh explorer) — context reach of the transformer

**Approach.** Treat the transformer's *context length* (how far back each prediction can see) as the lever, not
its width/depth/precision. Measure how much the leader's model still gains from more context at its current
window, extrapolate the gain from doubling the reach (by a longer window, or by a cheap recurrent / compressed
memory of older text), and price it against the extra inference time and bytes.

**What I deliberately do not assume.**
* that the shipped window is already at the knee of the bits-vs-context curve (the author may have chosen it for
  run time, not for bits);
* that long-range information is already captured by the CPU match/context models (measure the mixed gain, not
  only the transformer-alone gain);
* that more reach must cost attention over more tokens (a summary/recurrent memory can be O(1) per token);
* that a model trained at window L degrades gracefully when evaluated at a shorter window (check it).

**Falsifying experiment.** Evaluate the shipped transformer (CPU, bit-exact evaluator) on a fixed slice at window
L, L/2, L/4 (and per-position-in-window bits where the design allows). If bits(L/2) − bits(L) < 0.005 bits/token
(≈ 0.28 MB before mixing) and the mixed-stream gain is smaller still, doubling the reach is worth < ~0.2 MB and the
family is dead.

**Untried families (my list, written before reading the board).**
1. Integer/low-precision inference numerics (non-bit-exact) to free time — collides with 08-int-kernel, not taken.
2. Asymmetric conditional coding of the weights inside comp9 only (comp9 sees enwik9 before it needs its copy of
   the weights). Ceiling ≤ ~100 KB realistic.
3. Memory reallocation from transformer buffers to CM tables (likely 16-memory-tier). 100–300 KB.
4. Vocabulary size vs forward passes per byte (fewer, longer tokens). ~1 MB, needs GPU retrain.
5. **Context reach (this slot).** 0.3–1.6 MB.
6. Near-duplicate article edit-script coding (likely 18-repeat-elision). 100–300 KB.
7. Multi-token prediction heads, one forward pass per 2 tokens (near 19-multistream). 1–2 MB, GPU.
