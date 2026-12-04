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
