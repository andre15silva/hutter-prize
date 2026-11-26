# Slot 78 (fresh explorer): inserted context rows as the BUYER of freed hours

Claimed 2026-11-26 by fresh explorer 78, before reading the other slot files.

## Approach
The board lists ~12 h of run time that can be freed cheaply (≈5 h unused, separator folding ≈5 h at ≈ neutral
bits, speculative batching 1.5–2 h) and says none of them has a buyer. The one hours→bytes rate on the board above
40 KB/h is the leader's own inserted link-context rows (slot 10: ≈2.5 h for ≈180 KB, ≈72 KB/h), which the board
treats only as a cost to cut. I treat the inserted, uncoded context channel as the buyer: add new rows (chosen by a
deterministic CPU retriever over the already-decoded text, in the format the shipped model already reads), and
measure how many bytes per hour of inserted rows they buy.

Line: 0.3 MB of S = 0.0064 bits/token raw over 487 M tokens; with 12 free hours ≈ 220 M inserted rows, the channel
must earn ≥ 25 KB/h, i.e. ≥ 0.00053 bits/token per 18.4 M inserted rows (1 h).

## What I deliberately do not assume
* that freed hours have no buyer at ≥ 25 KB/h;
* that the leader's choice of which context rows to insert (and how many) is at its optimum;
* that verbatim repeats (already caught by the match model / SEMCACHE) are the only value of inserted text;
* that slot 20's 2,048-row optimum for attention reach says anything about the value of *chosen* rows.

## Falsifying experiment (≤ 10 % of budget)
Zero-shot GPU evaluation on a slice (no retraining): extra rows in the existing context-row format(s) for
(a) more of the same kind (more / longer link targets), (b) retrieved rows (most similar earlier article head).
Kill line (to be written in board/log.md before running, after reading how the rows are built): if the best arm
buys < 1/4 of the 25 KB/h line per inserted hour on coded rows, the family is dead (retraining to read a new class
could plausibly buy ×2–3, not ×4).

## Untried-families list (ceilings in my private notes)
1. (this) inserted context rows as the buyer of hours.
2. Explicit long-repeat pointers from a two-pass global parse (rows still fed as uncoded context): 0.05–0.3 MB.
3. A second neural model shipped once because comp9 can retrain it from enwik9 in spare hours: ≤ 0.05 MB (FLOPs).
4. Perturbed self-ensemble on hard rows only (zero-byte second dequantisation): ≤ 40 KB.
5. Bits-back over tokenisation ambiguity: ≤ 10 KB.
6. Skeleton-first coding inside sentences: likely < 0.
7. Encoder-chosen KDA state carry across article boundaries: ≤ 0.1 MB.
8. Joint revision-id / timestamp structure in page metadata (may collide with 09).
