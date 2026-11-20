# Slot 14 (fresh explorer) — whole-string model of link targets and page titles over the set of known titles

**Collision note (2026-11-20T03:30Z).** My first pick, a kNN memory over transformer states, is already in the leader
(SEMCACHE, about -730 KB, README §4.1), so I switched before measuring. Original text kept below for the record.

**Approach.** About half a million `[[...]]` link targets and 243k page titles are strings drawn from (nearly) one
closed set: the page titles of enwik9. The coder predicts them byte by byte from local context. A whole-string model
keeps the set of titles/targets seen so far with counts and recency, gives each candidate string a probability, and
is combined with the coder's own prediction as a Bayesian mixture at string level (exactly implementable byte by
byte as an end stage with posterior weights). Titles: the next page title is often a target linked earlier and not
yet used as a title.

**What I deliberately do not assume.** That the transformer + SEMCACHE + link context already know the global
title set (their memory is local or similarity-based, not a popularity-weighted closed dictionary); that link targets
are cheap because they are "copied"; that page titles are irreducible.

**Falsifying experiment.** Exact, on the slot-09 per-byte dump (first 10 % of the stream, exact final costs): for
every link target and title, the coder's cost b (sum of final bits incl. terminator) and the string model's cost a;
the string-level mixture cost -log2(w 2^-a + (1-w) 2^-b) with an online-learned w. Dead if the saving scaled to the
whole file is < 50 KB.

---
## Original claim (superseded)
### hidden-state memory (kNN-LM-style online context model)

**Approach.** Use the transformer's own internal representation (the final hidden state, or a projection of it) as
the *context* of an online adaptive count model: quantise it (random-projection sign bits / SimHash), hash it, and
keep counts of the tokens/bytes that followed that bucket earlier in enwik9. Its prediction is mixed in like any
other context model. This is a semantic, not literal, long-range memory over the already-coded prefix (the
kNN-LM idea of Khandelwal et al. 2020, made cheap enough for one CPU core).

**What I deliberately do not assume.**
* That the CPU context models already capture all the useful long-range repetition (they match literal byte
  contexts; this matches contexts by what the transformer "thinks").
* That a model trained on enwik9 has nothing left to gain from a datastore of enwik9 (kNN-LM gained most exactly in
  the train-set-as-datastore setting).
* That extra memory must come from extra weights (this adds 0 shipped bytes; cost is CPU time and RAM only).

**Falsifying experiment.** On a slice of enwik9 tokens: dump transformer final hidden states (CPU), build the
hashed-bucket count model online (causal), mix with the transformer's distribution and compare bits/token against
(a) transformer alone and (b) transformer mixed the same way with a literal n-gram count model of matched cost.
Dead if the gain over (b) is < 0.002 bits/token (≈ 0.1 MB) or costs more than ~1 CPU-hour per 100 KB.

**Untried families (my list).**
1. (this) hidden-state hashed memory.
2. comp9 trains its own weights (none shipped in comp9). Close to 12 tier 3.
3. Template/infobox structural model (parameter names/order from earlier uses of the same template).
4. Long exact duplicates via suffix array (cost of long repeats in the current coder).
5. Rules check: does "same program for comp+decomp" count embedded data once?
6. Encoder-chosen per-article latent code conditioning the transformer (bound: excess bits at article starts).
7. Integer/AMX/VNNI inference kernels (speed; close to 08).
8. Reversible text transforms that need retraining (capitalisation flags, number canonicalisation).

**Status 2026-11-20T03:58Z: negative, closed.** On slot 09's exact per-byte dump, the string-level mixture saves -1.0 KB
(targets) and -0.2 KB (titles). The oracle bound is <= 9.8 KB on the 10 % prefix. Template parameter names cost 0.38
bits each. There is no cold-start excess and nothing in long repeats. See docs/notes/14-title-dictionary.md.

---
## Family 2 (2026-11-20T04:10Z): retrieval as a *trained input* of the transformer (SEMCACHE-style neighbours fed in)

**Approach.** Today SEMCACHE's neighbour distribution is mixed in after the transformer (mixers, BITLSTM, end stage).
Instead feed it into the transformer as an input that the model is trained to use. To avoid the circularity (the key
is the state of the row that would use it), feed at row t the *followed* neighbours found at row t-1 that are still
consistent with byte t: the distribution of what came next after them, plus their mass and similarity. The model
learns when to trust them and can carry the information through its state.

**What I deliberately do not assume.** That post-hoc interpolation already extracts what a trained consumer would;
that a model trained 600 epochs on enwik9 cannot gain from retrieval (SEMCACHE's -730 KB says it can); that the
retriever's keys must come from the same model that consumes them.

**Falsifying experiments (cheapest first).** (1) CPU proxy on the coder stream (tiny byte-level transformer,
in-sample scoring): A = baseline + post-hoc kNN interpolation (SEMCACHE-like), B = model trained with the
followed-neighbour input (+ the same post-hoc interpolation). Dead if B - A gains less than ~25 % of A's own kNN gain.
(2) Only if (1) passes: a GPU fine-tune of the shipped model with the input, written and CPU-tested here.

**Status 2026-11-20T06:25Z (family 2): negative.** CPU proxy, jobs 18376012/18376013: the trained retrieval input nets
~5 % of the post-hoc kNN gain (within seed noise). The deployable self-keyed form is +0.17 bpc worse. No GPU request.
docs/notes/14-title-dictionary.md §6.
