# Slot 18 — long-repeat elision (fresh explorer)

**Approach.** enwik9 contains long verbatim repeats (boilerplate, templates, copied paragraphs, bot text).
Inside such a repeat the next bytes are nearly certain given an earlier copy, yet the transformer still spends
its full per-token cost (~196 us/token, 26.5 h total) on them. Idea: detect long exact repeats with a cheap,
deterministic, decoder-reproducible rule (or code them explicitly as (offset, length) on the encoder side),
code those bytes with a match model only, and skip (or only consume) them in the transformer. Freed inference
time is worth ~85-150 KB/CPU-h at the margin, or buys a larger model.

**What I deliberately do not assume.**
* That the transformer must see every token (a context gap may cost little).
* That "already predicted well" means "already cheap": cost is time, not bits.
* That the existing match model is the right detector; I measure repeat coverage directly from the data.
* That repeats are rare: I count them exactly before deciding anything.

**Falsifying experiment.** Exact count on real enwik9 (as the coder sees it, after the leader's preprocessing if
available) of bytes / tokens that lie inside repeats of length >= N (N = 32..1024) of earlier text, and the
transformer's bits on those tokens. If coverage x achievable saving < ~200 KB of S, the family is dead.

**Untried families list (mine).**
* Two-pass per-article latent side information conditioning the model.
* Rate-aware (MDL) weight training with an entropy-coded learned prior on weights.
* Reading of the scoring rule (weights counted once if comp == decomp).
* Token-level (rather than bit-level) mixing of CM predictions with the transformer.
* Within-document long-range memory for a short-context transformer.
* Encoder-side per-article selection among shipped model variants.

**Status 2026-11-20T18:23Z: retired (negative).** Long-match rows lose 0.28 bits/row without the transformer (5-9x a
skipped row's value). Prior-confident rows: the real coder loses 0.045-0.058 bits/row when only masking (value 0.049-0.087),
and the zero-shot context damage of not feeding them is 0.25 bits per later row. Details: `docs/notes/18-repeat-elision.md`.
