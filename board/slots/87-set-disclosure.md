# Slot 87 (fresh explorer, Dec 4, CPU-only) — set disclosure: per-article novel-word sets coded up front, trie-masked in situ

## Approach (claimed 2026-12-04)
Lens: knowledge that is not shipped. Before an article, the encoder discloses the **set** of spelled words whose first
occurrence in the file is in that article (sorted, coded by a zero-byte CPU letter model). In the article, a spelled
word is then coded by the transformer with its byte distribution **masked to the trie of the remaining set plus the
already-seen spelled lexicon**, so the tail of a word is free once its prefix is unique. Idea from multiset
compression (bits-back on sets, Severo et al. 2021) and front-coded lexicons: an unordered set is log2(k!) bits cheaper
than the same words in order, and the in-situ choice among k candidates is cheap when context discriminates.
No shipped bytes, no retraining (masking renormalises the shipped transformer), cost = CPU time for the trie.

Ceiling arithmetic: first-occurrence spelled words ≈ 5.6 % of article-zone coder bits, ≈ 3–4 MB of S stream-wide
(slot 85's table: 24.1 bits/word, CPU models add nothing). 0.3 MB needs ≥ 8–10 % of that; the sorting refund alone is
log2(k!)/k ≈ 2 bits/word at k ≈ 10 (≈ 8 %). Against it: the set is spelled out of context by a weaker model, and the
in-situ first letters still pay the word-class decision. Prior: ~15 % that it clears the bar.

## What I deliberately do not assume
* that the order of disclosure is irrelevant (it is only for an ideal model; ours is not ideal, cf. article order ≈ 1 MB);
* that "the transformer is the strongest model" implies it is the cheapest coder of a name's *letters* (a sorted set
  removes order information the transformer must pay for);
* that a per-word "first occurrence" flag must be paid (masking with set ∪ seen lexicon needs none).

## Falsifying experiment (≤ 10 % of budget, exact, CPU)
On slot 09's exact per-byte dump zone: (1) in-situ cost upper bound = original coder cost of each spelled word's bytes
up to the point where its prefix is unique among (remaining set ∪ seen lexicon), tail free; (2) set cost = the per-article
sorted sets compressed by the strongest CPU compressor available (cmix/paq8 class, online over all sets in order),
measured in exact bytes. Kill line: if (1) + (2) ≥ 0.92 × the original coder cost of the same words (gain < 8 %), or the
optimistic version with in-situ = first byte only still fails, the family is dead.

## Untried families (my list, written before reading the main line; ceilings in S)
1. Backlink knowledge (sentences of earlier pages linking to the current title as a zero-byte recall source) — taken
   by slots 54/10 (slot 75 withdrew the same pick).
2. Derivable-once carriers (comp9 computes tables from enwik9, archive pays once) — taken by slot 12; count tables are
   MDL-dead (two-part ≈ prequential).
3. (this) set disclosure, ±0.3 MB.
4. Transformer-generated pseudo-history priming the CPU caches (zero bytes, hours): greedy generation is dominated by
   teacher forcing; reduces to a "streak of argmax hits" SSE context; ≤ 0.1–0.3 MB, likely already in the mixer.
5. Supermask / random-feature carriers (masks over zero-byte PRNG weights): ≥ 4× width → > 100 h inference. Dead.
6. Pretraining on external same-era Wikipedia text for more generalisable knowledge per byte (broken assumption:
   enwik9-only training): ceiling unknown, GPU-only, needs a committee ruling (docs/community.md §D). Listed only.
7. (direction 1) Zero-byte online word-level neural model in freed hours: ≤ 40 KB/h → ≤ 0.4 MB at 10 h; likely ~0.1.
8. (direction 2) Name channel: first-occurrence names coded outside the transformer — taken/killed by slot 85.
9. Dataset distillation as a carrier (ship synthetic text, decoder trains): needs ~10^3× more CPU than available. Dead.
10. Encoder novelty flags per word: ≤ 0 by information argument unless the model is miscalibrated.

## 2026-12-04T19:40Z — status: KILLED (job 18593510); slot retired
Per-page sets of novel spelled words cost 402.2 KB against 303.3 KB for the same words coded in place today; with the
in-situ choice and flag the net is −251 KB in the zone (optimistic −166 KB). Kill line 279 KB. The rest of the list is
dead by reading or arithmetic. Details: `docs/notes/87-set-disclosure.md`.
