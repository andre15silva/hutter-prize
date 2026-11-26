# Slot 74 (fresh explorer): non-dictionary literals as units (numbers, URLs)

Claimed 2026-11-26 07:55 UTC.

## Approach
Direction 2 of the round (the split between preprocessor and network). The dictionary transform turns words into
codes, but everything outside the dictionary (numbers, URLs, identifiers) reaches the network as one token per byte or
short byte group. enwik9 has 34.5 M digit bytes in 11.2 M number literals (8.1 M digits in metadata, ≈ 26 M in text)
and ≈ 20 MB of `http://` URLs. The question: how many of the transformer's bits go to these literals, and how much of
that is structure a different representation (or a typed zero-byte model next to the network) could take, as opposed
to irreducible digits.

## What I deliberately do not assume
* that left-to-right decimal digits (with separators, no length) are the right unit for the network;
* that numbers and URLs are incompressible noise the network already prices correctly;
* that the dictionary transform's treatment of non-words is settled because words were tested (slots 34/52/55/70);
* that the CPU context models already exploit numeric structure (monotone lists, repeated values, lengths).

## Falsifying experiment (first, cheap)
Per-token cost of the shipped transformer on a slice of the real stream, split by literal class (digits in text,
digits in metadata, URL bytes, rest). Ceiling = D_lit × g × pass-through. Kill line: if the extrapolated transformer
bits on text literals D_lit < 10 MB (so that even g = 5 % at pass-through 0.6 gives < 0.3 MB), the family dies.
If it survives: an oracle split of literal bits into structured (repeated in window/article, sequences, dates,
derivable) vs residual, then one ladder A/B of a literal representation with kill line g < 2 %.

## Untried families (my list, written before reading the board)
1. Numeric/URL literals as units (this slot).
2. [dir 1] Per-bit gating of CPU context models by transformer/mixer confidence to free hours (buyer-limited).
3. Compressor/decompressor asymmetry: comp9 can run the network teacher-forced and has slack; anything comp9
   computes from enwik9 ships once (dictionary/tables ≤ 0.15 MB; CPU-fitted adapters tiny; count tables ≈ adaptive).
4. [dir 2] Section-level transposition across articles (group recurring section types of similar articles).
5. [dir 1] Zero-byte online-trained neural model bought with freed hours.
6. Data-derived layers (closed-form/SVD fits computed by comp9, shipped once at 1× price).
7. Slepian-Wolf / hash coding so comp9 needs no weights (dead by reading: encoder must know decoder code lengths).
8. [dir 1] Encoder-chosen donor passage inserted as context rows (likely a variant of slots 10/14).

## 2026-11-26 update: family 1 dead; switched
* Family 1 (literal units) killed at its line: digits 3.64 % + URLs 2.48 % of the coder's bits ≈ 5.2 MB of S (< 10 MB).
  Side finding below the bar: census median incomes are bracket interpolations L + W·a/f (structure real, ≈ 1.4–1.6
  bits/value, ≈ 6–7 KB per income field; ≈ 25 KB for all four).
* Families 2–8 of my list died by reading (2: freed hours have no buyer above ~40 KB/h; 3/6: slot 12; 4: chain rule, tables
  and categories already cheap (slots 27, 59); 5: ensembles need different weights (53); 8: slots 10/75).
* **Family 9 (new, claimed here): cache-aware states.** SEMCACHE is worth ≈ −730 KB of S with keys that are a by-product of
  CE training (a fixed random projection of the last MLP read). Train the representation *for* the cache: first a learned
  key map on the frozen states (shippable, ~25 KB per copy), then, if it pays, TRIME-style memory-aware training of the
  transformer (literature review idea 12, not started). Not assumed: that CE-trained states are already good kNN keys
  (slot 43 changed only the search and swapped among existing states; nothing was trained for retrieval).
  Ceiling: ≥ 0.3 MB needs ≥ +41 % of the cache's value. Falsifier (CPU + ≤ 1 GPU-h) and kill line in `board/log.md`.
* **2026-11-26 11:25Z: family 9 killed** (learned key maps +1.7 % / +3.2 % of the cache's gain vs the +15 % line; jobs
  18484321, 18484410). Slot 74 closed; write-up `docs/notes/74-literal-units.md`.
