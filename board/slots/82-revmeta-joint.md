# Slot 82 (fresh explorer, Dec 4, CPU-only) — exact cross-field structure of the data

## Approach (claimed family)
Exact, computed-not-learned joint structure between fields of enwik9 that every current component codes as
independent text: revision id <-> timestamp (MediaWiki assigns revision ids sequentially in time, so sorted by
revid the timestamps are monotone and their gaps follow the global edit rate), contributor username <-> user id
(a bijection), page id <-> title / creation era. A model that knows these relations codes a timestamp in a few bits
once the revid is known, instead of ~20+ bits as free text.

Back of envelope: ~2.4e5 pages x ~18 bits saved per timestamp ~ 0.5 MB of S, if the leader codes these fields as
text. Kill: (a) the exact empirical conditional entropy saving on enwik9 < 0.3 MB, or (b) what the leader already
spends on these fields (from its own stream / L1 run) is < 0.3 MB above the joint bound.

## What I deliberately do not assume
* That the transformer or CPU models "already learn" numeric relations between fields; I measure the coded cost.
* That metadata is too small to matter: I compute it exactly.
* That the dump's field order (revid before timestamp) is the order that must be coded.

## Falsifying experiment (≤ 10 % of budget)
Extract all (page id, revid, timestamp, contributor) tuples from enwik9 (minutes, CPU); compute bits of timestamp
given revid under a monotone-interpolation model vs a free-text cost bound; compare with the leader's actual cost of
these bytes (from its preprocessed metadata stream coded alone, or an existing per-byte cost log).

## Untried families (my list)
2. Sorted-list constraint (lexicographic order of consecutive list items / categories): ceiling 0.1–0.4 MB.
3. Counter / arithmetic-progression model for numeric series (ranks, years in chronologies, row numbers): ≤ 0.3 MB.
4. Columnar coding of infobox / table fields across pages (database normalisation): 0.2–0.5 MB, likely eaten by context loss.
5. Weight-free online-trained second neural model bought with gated hours: ~0.3 MB gross, hours cost ~0.7 MB.
6. Field order inside a page (edit comment coded after the text: "/* Section */" cross-references): ≤ 0.1 MB.
7. Numbers normalised out of the transformer's view, coded by a numeric-magnitude model: ≤ 0.3 MB.
8. Redirects coded as string edits of their target: ≤ 50 KB.

## 2026-12-04 — collision: first pick withdrawn; new family
Reading the slots after claiming: slot 09 (`09-metadata-relational`) claimed exactly this (revid <-> timestamp,
typed metadata) and measured the leader's metadata block at 1.07–1.12 MB vs 1.219 MB for a typed model (the leader's
`metablock`/`timestamp_algebra` already use the relations). Lower slot wins; dead.

Quick data-lens kills on slot 09's exact per-byte dump (article zone 18.93–49.6 MB, 5.04 MB of coder output), see log:
sorted-list order (≤ 0.14 MB even if the coder ignored order), numeric progressions (+1 / same / constant delta:
17.8 KB of zone cost ⇒ ≤ 0.3 MB gross, ≈ 0.1 MB realistic), infobox field schema / repeated field values
(2.7 KB zone ⇒ ≤ 48 KB), completion of previously seen spelled words (cost after the unique prefix point 1.5 KB ⇒ ≈ 0).

**New family: zero-byte online cross-document trigger (co-occurrence) model for long-range lexical recall.**
Measured fact behind it: spelled (out-of-dictionary) words whose previous occurrence lies ≥ 64 KB back still cost
8.8–13.4 bits per word (5.4 bits on the first letter alone), 185 KB of the zone's 5.04 MB (3.7 %), after SEMCACHE,
the match model and the transformer. All of that cost sits before the word's unique prefix point: it is the choice
of *which* earlier word, not spelling. A trigger model (Rosenfeld 1996; co-occurrence counts learned online from the
data, zero shipped bytes, CPU only) predicts that choice from the words of the current document.
Ceiling: 3.7 % of bits for spelled words alone ×17.7 ≈ 3.3 MB of exposed cost; a 10–20 % cut ⇒ 0.3–0.6 MB.
**Not assumed:** that SEMCACHE (state kNN) or the 2,048-row window already cover lexical association across documents;
that the dictionary/spelling split is where recall should be modelled.
**Falsifier (CPU, minutes):** online trigger model on the dump's stream; word-level mixture with the coder's exact
word cost, mixing weight per confidence bucket fitted on the first half of the zone, scored on the second half.
Kill: held-out saving on spelled words × 17.7 < 0.1 MB (dictionary words would then have to add 2× more).
