# Slot 87 (fresh explorer, 2026-12-04, CPU only): set disclosure of novel spelled words — DEAD

## What
Lens of this round: knowledge that is not shipped. Before each page, the encoder would disclose the **set** of
spelled words whose first occurrence in the file is on that page, sorted and coded by a zero-byte CPU letter model.
In the page, the coder's byte distribution on spelled-word letters would be masked to the trie of the words that can
occur there, so a word's letters after its unique prefix are free. Sources: multiset compression (an unordered set is
log2(k!) bits cheaper than the same items in order; bits-back on sets, Severo et al. 2021) and front-coded lexicons.
No shipped bytes and no retraining (masking renormalises the shipped transformer). Ideal models are indifferent to
the order of disclosure; ours are not (the article order alone is worth ~1 MB), which is the assumption I tested.

## How it was measured
`harness/explore87/set87.py` on branch `exp/87-set-disclosure` (commit ac4ef0a), job 18593510 (1 core, 46 s).
Result `harness/explore87/set87-18593510.json` (also `$HP_WORK/runs/87-set/full.{json,npz}`, set text `sets_*.txt`).
* Data: coder stream `runs/45-headroom/stream_full.bin` (checked equal to the dump bytes), slot 09's exact per-byte dump
  `runs/09-dump10/09-dump/l1_dump.bin` (final coder cost per byte), page table `pkg/neif2-full/pkg/seiten.tsv`.
  Article zone 18.93–49.6 MB (5,043.7 KB coded). Word definition as slot 85 (runs of a–z or escaped raw bytes `0x0C X`,
  ≥ 2 symbols, escapes cost both bytes); 1-symbol runs stay in the lexicon so the masks are valid.
* In-situ cost, upper bounds (masking can only lower a letter's cost):
  * (a) trie = every word whose first occurrence is on a page ≤ the current one (no flag needed): pay letters up to
    the unique prefix (Fenwick tree over the sorted lexicon for predecessor / successor).
  * (b) first occurrences masked to the page's not-yet-used set only, repeats unchanged, plus an adaptive new/repeat
    flag on every spelled word.
  * optimistic: first occurrences pay only their first letter.
* Set cost, exact code lengths: Witten–Bell letter model (orders 0–4, online over all sets in file order, warm from
  byte 0) with front coding (LCP with the previous sorted word, adaptive count model) and an adaptive set-size code;
  also xz -9e / zstd -22 / brotli -11 on the set text (marginal bytes of the zone part).

## Numbers (zone; 101,409 first occurrences on 7,121 pages, set size mean 14.2, median 7)
| item | KB | bits/word |
|---|---:|---:|
| coder cost of the first occurrences today | 303.3 | 23.9 |
| set cost, WB + front coding | 402.2 | 31.7 |
| set cost, xz / zstd / brotli | 429.9 / 439.3 / 432.1 | ≥ 33.9 |
| sorting refund log2(k!) (already inside the set cost) | 45.7 | 3.6 |
| in situ (b): letters up to the unique prefix in the page set | 101.0 | 8.0 |
| of which the first letter | 69.2 | 5.5 |
| new/repeat flag (b), on 647,894 spelled words | 51.1 | 0.63 per word |
| in situ (a), first occurrences / repeats (repeats today 341.2) | 240.5 / 339.6 | |

Net change of the zone's cost (positive = saving): (a) **−337.7 KB**, (b) **−251.0 KB**, optimistic **−166.5 KB**.
Pre-registered kill line: set + in situ must be < 0.92 × 303.3 = 279.0 KB; the set alone is 402.2 KB. **Dead.**

Even a set coder as good as the transformer is *in context* (303.3 − 45.7 refund = 257.6 KB) loses: (b) −106 KB,
optimistic −23 KB. Break-even for (b) needs the set at ≤ 151 KB, 11.9 bits per novel word.

Why:
* The in-situ choice among the set plus the new/repeat flag cost 152 KB; the order information that sorting removes is
  only 46 KB. Disclosing the set moves information around; it does not remove any.
* The transformer is in-sample on these names. It spells them in context at 23.9 bits/word, 25 % below an order-4
  letter model *with* front coding and the sorting refund (31.7). About two thirds of a novel word's cost is its tail
  after the unique prefix (≈ 200 KB of 303), and that is exactly what the out-of-context set coder must pay again.
* Side fact: masking repeats to the seen lexicon saves 1.6 KB of 341.2 KB. The coder already gets the tails of
  repeated spelled words almost free (consistent with slot 84's ≈ 70 KB for any recall model).

## Other families on my list (written before reading the main line)
| family | verdict |
|---|---|
| backlink sentences of earlier pages as a zero-byte recall source | slots 54 / 10 (slot 75 withdrew the same pick) |
| derivable-once carriers (comp9 computes tables from enwik9, archive pays once) | slot 12; count tables are MDL-dead (two-part ≈ prequential) |
| transformer-generated pseudo-history priming the CPU caches | greedy generation is dominated by teacher forcing; it reduces to a top-1 streak context, and the leader already has a top-1 correction stage with the previous byte's top-1 miss, match agreement and expert agreement as features (`Predictor::TreffCorrect`, upstream `src/predictor.cpp`). Dead by reading |
| supermask / random-feature weights (knowledge in masks over zero-byte PRNG weights) | needs ≥ 4× width ⇒ > 100 h of inference. Dead on arithmetic |
| pretraining on external same-era Wikipedia text | GPU-only and needs a committee ruling first (docs/community.md §D). Not tested |
| zero-byte online word-level neural model in freed hours | CPU models add nothing where the transformer is in-sample (slots 17, 54, 85, and this slot). Dead by reading |
| name channel outside the transformer | slot 85 (killed) |
| dataset distillation (ship synthetic text, decoder trains) | ~10³× more CPU than the limit. Dead on arithmetic |
| per-word novelty flags | the flag alone costs 0.63 bits per spelled word (51 KB per zone); repeats gain 1.6 KB from it. Dead |

## What it would take to ship
Nothing; dead.

## What I would try next
Nothing on the CPU. This slot adds one more measured case to the pattern of slots 82–85: the shipped transformer,
in-sample and in context, beats every zero-byte carrier I can build on novel material. Disclosure order was the last
untested lever of that kind that I could find, and it loses by information accounting, before any modelling detail.
