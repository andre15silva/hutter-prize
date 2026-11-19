# Slot 11 (fresh explorer): canonical-tokenisation masking

**Approach.** The transformer is trained on the output of one deterministic tokenizer, yet at coding time its
softmax spreads probability over every vocabulary token, including tokens that the tokenizer can never emit in
that position (non-canonical continuations: e.g. under greedy longest match, token t cannot follow token p when
bytes(p)+bytes(t)[:k] is itself a vocabulary token). The decoder knows the previous tokens, so it can zero that
mass and renormalise for free (no weights, no side info, little time). Gain per token = -log2(1 - invalid mass),
before mixing. Generalisation: any exactly derivable constraint on the next token (or next byte) that the model
does not perfectly respect.

**What I deliberately do not assume.** That a well-trained model already puts negligible mass on impossible
tokens; that the mixer/SSE stages already remove such mass; that the tokenizer is truly canonical (it may admit
several tokenisations, in which case the question becomes which one is cheapest to code); that the gain at
token level survives the token-to-bit conversion used by the leader.

**Falsifying experiment.** Run the shipped transformer on CPU over a slice of the real token stream, compute
the exact set of tokens that are impossible at each position given the tokenizer, and sum their probability.
If the mean -log2(1-m) is below ~0.001 bits/token (< 60 KB of S), the family is dead.

**Untried families (my list, ceilings are back-of-envelope):**
* B. Final-probability precision / clamp loss in the arithmetic coder on near-certain bits (0-0.2 MB).
* C. Non-weight program bytes (~300 KB counted twice): smaller binary, stronger packer, bootstrap (0.1-0.4 MB).
* D. Offline-optimised per-segment side information choosing among N coder configurations (0.1-1 MB).
* E. kNN-LM datastore of past hidden states, no weight bytes (0.5-3 MB, RAM-blocked).
* G. Semi-static global priors: ship an offline-learned initial state for CMs/mixers to cut learning regret (<0.1 MB?).
* F. Kernel-level inference speed-up (treated as a variant of 08, not pursued).

**Status 2026-11-20: negative, closed.** The leader's `Gram` automaton (src/run_mode.h) already skips every bit its
stream format fixes; masking the transformer/PPMd rows on the remaining bits is worth ~3 KB (job 18373984).
Whole-file successor tables cost 2.5-4x what they save at every context order (jobs 18374063, 18374106). Coder
precision (B) bounded at <= 11 KB; learning regret (G) flat in slot 09's dump. See docs/notes/11-canonical-tokens.md.
