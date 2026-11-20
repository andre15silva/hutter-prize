# Slot 10 (fresh explorer): computable numeric content (derive, don't predict)

**Approach.** Part of enwik9's text is a deterministic function of text that precedes it: unit conversions
("2.3 square miles (6.0 km²)", "10 km (6.2 mi)"), the bot-written US census articles (36,375 of them: km²
areas, "% water", population and housing densities per sq mi and per km², all computable from earlier numbers up
to rounding), and similar arithmetic relations. A sequence model (transformer or CM) has to *predict* those digits;
a reversible transform can *compute* them and code only a short residual (usually "matches the computed value"
or a small rounding offset). Coded as a reversible preprocessing step (replace derivable numbers by residual
codes) in front of the existing stack.

**Deliberately not assumed.** That a model pretrained on enwik9 has learned the arithmetic (it may only get the
leading digit); that every byte must be predicted rather than computed; that the bot text is "already cheap"
because it is repetitive (its template words are cheap, its numbers are not); that the transformer must see the
derived digits at all.

**Falsifying experiment.** (a) Exact count, on all of enwik9 (CPU minutes), of number tokens that a fixed rule set
reproduces exactly from preceding numbers, and their digit count. (b) What the leader pays for those digits: the
shipped transformer's per-token cost on a sample of census articles (CPU evaluation), and/or an L1 coder run on a
slice with vs. without the derived numbers. Dead if (b) on the derivable digits, scaled to the whole file,
is < ~100 KB.

**Untried families (my list).**
* Relational model of XML page metadata (taken by slot 09).
* Zero-byte weights: PRNG-generated base weights + small trained deltas (needs GPU).
* Inference-kernel performance engineering (achieved FLOP/s vs single-core peak) -> hours -> bytes.
* Non-parametric retrieval (kNN-LM over hidden states of already-coded text), free in bytes, costly in time.
* Article reordering by similarity (permutation cost vs gain).
* Stream separation: transformer only on prose, cheap specialised models on markup/tables.
* Shrinking comp9 via K(W | enwik9) (weights predictable from data statistics; expected ~0).

**2026-11-19 update.** Computable numbers: dead (non-census conversion digits <= 18-26 KB of S even at 3.32
bits/digit; the leader already feeds them as hints). Switched to "bytes decoupled from FLOPs" (cross-layer weight
sharing, PRNG-frozen weights) — see `docs/notes/10-computable-numbers.md` and branch `exp/10-shared-layers`.

**2026-11-19 ~20:30Z, new list (from the measured pattern: the transformer is worth far more per row and per parameter
than its time or bytes; so give it more information per row, or more rows per hour).** Ceilings in S, cheapest falsifier.
1. **Cross-document context (released by the main line), CLAIMED.** No reset at page boundaries in the leader's
   similarity order (the KDA state and the 2,048 window see the previous page). 36.9 % of scored rows see < 2,048 rows
   of context; slot 03: plain tail carry without retraining is worse (+0.005-0.007), estimate with fine-tune
   <= 0.3-0.5 MB. Falsifier: trained-for-carry vs reset small models on the leader's stream (CPU), then a full-package
   fine-tune arm (GPU).
2. Semantic retrieval channel as a transformer *input* (SEMCACHE neighbour's next byte + similarity class, as the match
   channel): 0.3-1 MB?; needs a package with precomputed features + retraining. Falsifier: complementarity of SEMCACHE
   and transformer on dumped rows.
3. CPU-expert hints as transformer inputs (fxcm favourite byte + confidence): 0.5-1.5 MB?; adjacent to slot 09's
   loss-location study — left to slot 09.
4. Inserted-row reallocation (drop low-value fed classes, add lower-case-link context): <= 0.4 MB (all 56 M inserted
   rows = 2.7 h); falsifier L1 ablation per class (value incl. shift is an upper bound).
5. Summary-first page order (categories/infobox in front): chain-rule-limited, < 0.2 MB; CPU proxy.
6. Per-document topic side-information row: costs ~1 B/doc, chain-rule-limited, < 0.1 MB.
7. Wider softmax window (2048 -> 4096): beehive's 1536->2048 was -0.004 bits/token; doubling ~+7 h; dead on paper.
8. Rows per hour (kernels, speculative batching, word units): held by slot 08.
