# Slot 74 (fresh explorer): literal units, then cache-aware keys — both killed at their lines

_2026-11-26. Code: branch `exp/74-literal-units` (worktree `$HP_WORK/wt/74`), `harness/slot74/`. Evidence:
`$HP_WORK/runs/74-literal/`, `$HP_WORK/runs/74-census/`, `$HP_WORK/runs/74-cache/`. GPU 0.74 A100-h, CPU ≈ 2 core-h._

## 1. Family 1: numbers and URLs as units (direction 2) — dead by share
Idea: everything outside the word dictionary (numbers, URLs) reaches the network byte by byte; a different
representation, or a typed model, might take the structure out. Kill line (slot file, before measuring): dead if the
coder's bits on text literals extrapolate to < 10 MB of S (even a 5 % cut at pass-through 0.6 would be < 0.3 MB).

Slot 09's L1 dump (exact final coder cost per stream byte), article zone 18.93–49.6 MB (`lit_share.py`):

| class | bytes | share of bits | bits/byte | ≈ MB of S |
|---|---:|---:|---:|---:|
| digits | 3.33 % | 3.64 % | 1.438 | 3.1 |
| URLs (`\x8eJ//…`, 23,599 spans, 42 bits each) | 2.47 % | 2.48 % | 1.32 | 2.1 |

≈ 5.2 MB < 10 MB: dead. (Slots 27/37/64 had the digit share; URLs were new.) Raw enwik9 has 34.5 M digit bytes
(8.1 M in `<id>/<timestamp>/<ip>`) and ≈ 20 MB of URLs; both are already cheap in the leader's stream.

### Side finding (below the bar): census median incomes are interpolations
Census-2000 medians are linear interpolations inside an income bracket: value = L + W·a/f with f = households (families)
in the median bracket and a = N/2 − cumulative count (half-integer when N is odd). Example, Pleasant Lake MN:
$56,346 = 50,000 + 10,000·33/52; female $26,579 = 25,000 + 2,500·12/19. An exact mixture likelihood over f
(`income_lik.py`, 35,600 records) saves **1.43 / 1.62 bits per value** (household / family) against uniform-in-bracket;
a random control is 0.8–0.9 bits *worse* under the same model, so the structure is real. ≈ 6–7 KB per field, ≈ 25 KB for
the four medians, before what the leader's `$2,500 bracket + position` token already captures. A free small item for the
census coder (`censblock_zahl.h`, `Einkommen`), not a family.

## 2. Family 9: keys trained for SEMCACHE (TRIME-style) — dead
Idea: SEMCACHE (≈ −730 KB of S) keys on a fixed random projection of a state trained only for CE. Train the key (and, if
it pays, the network) for retrieval. Cheapest subset first: a learned key map on the frozen states, shippable at
12–25 KB per copy. Kill line (log, before running): < +15 % over the engine key in the same proxy.

Proxy (`keymap.py`): slot 43's exact dump (p2l2x20). Queries: 421,761 random lookups in [85 M, 99.2 M). Memory: all
48.3 M stores, causal (≥ 1,024 bytes before the query), same previous byte. Exact top-32 by cosine, readout
exp((s − s_max)/τ), mixed with p_tf(y) per (s_max decile × p1 bin), 2-fold cross-fitted. Maps trained with a
memory-augmented softmax (NCA/TRIME loss, same-pb contrast) on lookups in [50 M, 70 M) against stores in [30 M, 50 M),
initialised at the least-squares fit of the engine projection (cosine 0.995).

| arm | best τ | mixture gain (bits) | vs engine key |
|---|---:|---:|---:|
| engine's own readout (SimHash + followers, from the dump) | – | 8,003 | – |
| engine key ck, exact top-32 | 0.01 | 9,220.8 | 0 |
| learned map xl 192→128 | 0.0146 | 9,378.2 | **+1.7 %** |
| learned map [xl, x12] 384→128 | 0.0129 | 9,513.9 | **+3.2 %** |

A first run with memory cut at 85 M (no recent entries) reproduced only 22 % of the engine's gain and read −15 %; the
causal re-run is the valid one. Both fire the kill line. +3.2 % of 730 KB ≈ 23 KB before the map's bytes ⇒ ≈ 0.
The CE-by-product keys are already about as good as keys trained for kNN on the same states; for TRIME retraining to
reach 0.3 MB it would need ~13× the frozen map's effect.

## 3. The rest of my list (dead by reading)
Per-bit CM gating (frees hours; no buyer above ~40 KB/h); comp9-derived / ship-once parameters (slot 12); section-level
transposition (chain rule; tables and categories already cheap, slots 27/59: 6.7 bits per category line); online-trained
zero-byte network (ensembles need different weights, slot 53); encoder-chosen donor rows (slots 10/75); Slepian-Wolf
coding without weights in comp9 (encoder must know the decoder's code lengths); census record model (≤ 0.15 MB: values are
already counts on known denominators; incomes above are the one unexploited structure).

## 4. Next (if anyone wants it)
Port the income-interpolation likelihood into the census number coder (CPU only, ≈ 25 KB, needs an L1 run on the census
block, ~30 min). Nothing in my list reaches 0.3 MB.
