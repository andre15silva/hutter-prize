# Slot 35 — gauge fixing: remove exact parameter symmetries of the transformer (fresh explorer)

**Approach.** The shipped transformer is paid for in bytes (twice), and its function is invariant under exact
reparametrisations: per head, (W_v, W_o) -> (W_v M, M^-1 W_o) for any invertible M (GL(d_head)); (W_q, W_k) likewise
unless the positional scheme breaks it (RoPE leaves only a small commutant); a rotation of the residual stream when the
norms carry no per-channel gain (or the gain is absorbed); permutation of MLP hidden units and of heads. A container
that stores full matrices pays for "which representative of the orbit" — redundant degrees of freedom. Gauge fixing
(e.g. a d_head x d_head block of W_v set to I, or triangular, known to the decoder) removes them at identical function
class; canonical ordering removes log2(n!) per permutable set from both copies at zero loss.

**What I deliberately do not assume.** That the int4 container is already free of this redundancy; that QAT's rate
term removes it on its own (it cannot: a gauge orbit has constant loss, the rate term only picks a cheap point on it,
it does not stop the coder paying for the point); that the gain is only the textbook dof count (quantisation grids
are not gauge-invariant, so the real number can be larger or smaller); that RoPE or norm gains are present.

**Falsifying experiment (cheap, CPU).** (1) Read the leader's architecture and container format; count the redundant
dof per symmetry exactly. (2) Exact bytes those dof occupy in the container (entropy-coded size of the blocks that
would become implicit). (3) Post-hoc: gauge-fix the dequantised weights, requantise on the same grid, measure exact
container bytes and bits/token on a CPU slice with the transformer evaluator. Kill if redundant dof x bits/param
< 30 KB of S, or if post-hoc requantisation damage exceeds what one QAT fine-tune can plausibly recover.

**Untried families (my list, written before reading the main line).**
1. (this) exact-symmetry removal / gauge fixing.
2. Bits-back coding of the archive's weight copy with a decoder-computable Laplace posterior (bits from a
   w-independent prefix stream); ~0.25 bit/param where computable, needs decoder-side curvature (last layer only fits).
3. External-corpus pretraining before enwik9 training (offline design is unlimited; ships nothing extra).
4. MDL-weighted training against singleton memorisation (facts seen once are cheaper in the stream than in 2x weights).
5. Bits-back over parse ambiguity of the preprocessor (several valid encodings of the same bytes).
6. Integer-exact batched inference (only worth it if freed hours find a buyer).
7. Rotation reparametrisation (incoherence) folded into weights before QAT.

**2026-11-24 update.** Gauge fixing killed by exact count (ceiling 27.7 KB of S: only V/O GL(64) of the 4 softmax
layers and the residual O(192) survive RoPE/QK-norm/conv+SiLU; permutations already coded by NP2's bits-back).
Switched within the same theme (structure of the loss around the shipped codes) to **35b: loss-geometry-aware coding
of the int4 weights**: (i) soft / relative-entropy coding of the codes (bits-back through shared randomness; the
decoder needs only the prior), (ii) input-coupled (GPTQ/OBQ) rounding at equal grid and entropy. Not assumed: that
QAT's STE rounding already exploits the coupling between weights; that the diagonal Fisher picture is adequate.
Falsifier: K-FAC ceiling (CPU, from slot 31's factors), cross-shard gradient energy vs the independent-rounding
prediction, then the real loss of GPTQ-rounded codes on held-out documents (CPU forward).
