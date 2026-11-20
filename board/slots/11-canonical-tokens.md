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

## Round 2 (lead's request, 2026-11-20)
**C (program bytes): negative.** Exact packed bytes: the entry's packer beats paq8px -12L by 1.3-1.8 %; fast group
-O2 saves 2,940 B of S (unverified for speed/exactness), -Os everywhere 16,375 B (not runnable in time), minsize on
cold functions +190 B. **D (per-window settings as side info): negative**, <= ~16 KB from 19 existing L1 runs.
See docs/notes/11-round2.md.

**Fresh list (data from board/log.md, not framing), ceilings in S:**
1. Offline calibration table for transformer rows: class-conditional temperature + PPMd exponent, fitted offline on
   enwik9 and shipped as a few hundred bytes (classes: grammar state x confidence x position). Ceiling = tf-alone gain
   x pass-through; falsifier: CPU engine replay, fit on one document sample, evaluate on others. **CLAIMED.**
2. Larger offline-trained frozen final-stage networks (BITLSTM returns ~535 KB for ~45 KB of weights): 0.1-0.5 MB?;
   needs the BITLSTM training pipeline + an L1 run (borders on 06).
3. BITLSTM weights at int8: <= 10-15 KB; one L1 run.
4. Dictionary re-optimised for the transformer (spelled letters are 11.5 % of bytes, 13.7 % of bits): unknown,
   needs retraining (borders on 08's word units).
5. Distillation from a large teacher into the int4 student: needs GPU, borders on 04.
**Round 2 result:** item 1 (calibration table) negative, job 18374458: best global (T, a) is the identity, per-class
tables lose out of sample. Slot 11 has four closed families; see docs/notes/11-round2.md.
**Round 3 (lead's request): larger offline-trained final-stage nets — negative.** Width priced out by its quadratic
time (48 cells: net 0..+2 KB worse); a 4x wider transformer sketch overfits; byte-level re-mixing of the experts
-133 B on 5.4 MB; int8 weights <= 3 KB. See docs/notes/11-final-stage.md.
