# Slot 13 (fresh explorer): precision floors in the probability path

**Approach.** Measure and remove the cost of finite resolution between the models and the arithmetic coder:
probability clamps (stretch/squash domain, mixer/SSE output limits, 12/16-bit probability quantisation), arithmetic
coder range precision, and rounding when token distributions are turned into binary decisions. enwik9 has long
near-deterministic stretches (markup, boilerplate, long matches); every binary decision there pays at least the clamp
cost (1/4096 -> 0.00035 bit/decision; ~8e9 decisions). Fix = wider clamps / higher precision in the final stages:
zero model bytes, ~zero CPU time.

**What I deliberately do not assume.** That the final probability path is "already exact enough"; that the
transformer+mixer stack is the only place bits are lost; that gains must come from better models rather than from the
plumbing between model and coder.

**Falsifying experiment.** Read the coder/mixer/SSE precision limits in the leader's source; then an instrumented L1
prefix run that logs, per coded bit, the final probability and the pre-clamp probability, giving the exact bytes lost
to clamping/quantisation. If the exact loss on the prefix extrapolates to < 20 KB on enwik9, the family is dead.

**Untried families (my list, not claimed).**
* Integer-arithmetic transformer inference (int8 activations x int4 weights) to free CPU hours (slot 08 may own this).
* Conditional computation in the transformer (activation-sparsity skip, early exit).
* Disk as memory: the 100 GB temp disk for larger CM tables / indices.
* Transformer hidden state as a context for online-adaptive CM models (learned context quantiser).
* Encoder-side per-article latent code that conditions the transformer (side info about the future).
* Constant-cost-per-token architecture (SSM / linear-attention hybrid) to trade attention time for params.
* Link-target / title-dictionary model for [[...]] links.
