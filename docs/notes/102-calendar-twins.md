# Slot 102: calendar day<->year twins (J008 deletion, J006 expert)

Branch `exp/102-calendar-twins`. Code is in `harness/explore102/`:
* `twins.py`: raw parse, stream mapping, window prices, J006 bound;
* `diag_order.py`: maps stream pages to leader ranks;
* `prep_slice.py`: writes the cold-slice order;
* `dump_cost.py`: computes the per-line dump costs.

## 1. What the calendar block is (exact, job 18827067)
Stream page k (the segment after the k-th page anchor) is leader rank k+1. Rank 0 precedes the first anchor. This
was checked on 2,325 of 2,327 plain-text titles (`diag_order.py`, job 18826935). Slot 76's `list_items.py` read
the order file's second column as a page index, but it is a page id, so its per-zone counts are unreliable.

The calendar block is leader ranks 143,227-146,643 (3,417 pages), stream 294,233,842-304,323,757 (10.09 MB).
It starts at the BITLSTM's calendar weight-slot switch (`bit_head.cpp`: `pages >= 143227`). Stream bytes and
window-priced coded bytes per KalKey group are below. Group 0 includes 689 numeric non-year titles ("8086") that
sit outside the block.

| group | pages | stream bytes | coded (leader windows, uniform) |
|---|---:|---:|---:|
| 0 years | 3,235 | 5.37 MB | 504 KB |
| 1 decades | 422 | 0.53 MB | 52 KB |
| 2 centuries | 64 | 0.21 MB | 20 KB |
| 3 millennia | 13 | 0.05 MB | 5 KB |
| **4 days (300.36-303.99 MB)** | 367 | **3.63 MB** | **319 KB** |
| 5 months | 12 | 0.05 MB | 5 KB |
| 6 month-year | 33 | 0.24 MB | 33 KB |
| 7 Births/Deaths in | 3 | 0.05 MB | 8 KB |

## 2. Day-page list lines vs their year-page twins (53,429 day-page list lines; 40,148 dated year-page entries)
| class of a day line (vs year page Y, same date and section) | lines | stream bytes | window-priced |
|---|---:|---:|---:|
| exact render (date link <-> year link swapped) | 6,002 | 302 KB | 26.5 KB |
| same text after the link; only the `*`/separator spacing differs | 5,767 | 275 KB | 24.1 KB |
| equal after normalising b./born, ndash, trailing dot | 2,498 | 142 KB | 12.4 KB |
| same first link, different wording | 8,170 | 504 KB | 44.5 KB |
| no twin on the year page | 22,153 | 1,282 KB | 112.9 KB |
| unparsed / non-event sections | 8,839 | 442 KB | 39.0 KB |

J008's deletable set (exact + spacing variants, kept only where a year-sorted merge puts them back in place) is
**9,831 lines**, 490 KB of stream: 42.9 KB at the uniform window rate, 53.9 KB at the list-only rate. 1,938 lines
were demoted for order. The page style leaves 33 exceptions. Rendered-or-not flags over 40,147 candidates cost
≈ 4.0 KB if coded iid.

b./d. year<->year pairs: 9,086 deaths lines carry `(b. [[B]])`. For 5,936 of them a births entry exists on page B,
and 4,026 are exact renders with the note swapped. The part after the date link is 180 KB of stream, 20.2 KB at the
window rate. The death date itself must still be coded.

## 3. J006: analytic bound, KILLED
* Twins of any class: 22,437.
* Rank-0 hits: 16,743 (74.6 %). The first unused year-page candidate with year >= the previous entry's year is the
  twin. A further 5,250 twins are at rank 1-2.
* Empirical entropy of the year delta between consecutive day entries: 4.98 bits.

Bound = 16,743 × (6.7 + 4.98) × 0.6 / 8 = **14.7 KB**, or 16.7 KB with the b./d. add-on (4,026 × 6.7 × 0.6). The
kill line is 30 KB. Even with every one of the 40,148 dated year-page entries a rank-0 twin, the bound is 35 KB,
and without the 0.6 capture the measured hits give 24.4 KB. **Killed.**

## 4. J008: cost of the deletable lines (cold slice), KILLED
**No dump covers the block.** Slot 24's ship dump stops at 149.8 MB, and a warm L1 run to 304 MB is ~60+ core-h. So
I ran a cold slice:
* build `09-ord` (slot 09: leader tree, `-DL1_HARNESS=1 -DL1_DUMP=1 -DL1_SHUF=1`);
* `L1_ORDER_IN` moved the 3,417-page block to the front of the ordered units (`prep_slice.py`);
* the L1 run stopped at 29,022,714.

Job **18827049**: 2 cores, 2:55 h, 5.9 core-h. Output in `runs/102-slice/09-ord/l1_dump.bin`. The block was coded
at dump offset 18,932,800-29,022,714.

The 09-ord stream is not byte-identical to `stream_full.bin`: it lacks the alias-substring dedup in some links. The
line structure is the same, 345,430 of 345,468 lines (99.3 % line-head agreement), so `dump_cost.py` maps leader
lines to dump lines by index.

Calibration, warm (leader's exact window costs) / cold (slice dump) on the same lines:

| span | stream bytes | warm | cold | warm/cold |
|---|---:|---:|---:|---:|
| years, decades, centuries | 6.13 MB | 576.7 KB | 635.2 KB | 0.908 |
| **days** | 3.63 MB | 319.4 KB | 334.8 KB | **0.954** |
| months .. Births/Deaths in | 0.33 MB | 45.5 KB | 55.4 KB | 0.821 |

Exact cold cost of day-page list lines by class (dump `fin`), split into date link / first link (name) / rest:

| class (deleted?) | lines | cold KB | window-priced KB | bits/line | date | name | rest |
|---|---:|---:|---:|---:|---:|---:|---:|
| exact render, deletable | 5,142 | 13.6 | 22.9 | 21.1 | 5.5 | 14.1 | 1.5 |
| spacing variant, deletable | 4,689 | 12.3 | 20.0 | 21.0 | 4.6 | 14.5 | 1.9 |
| exact/spacing, demoted (order) | 1,938 | 4.9 | 7.7 | 20.2 | 3.5 | 15.0 | 1.7 |
| normalised-equal | 2,498 | 7.7 | 12.4 | 24.5 | 6.4 | 13.3 | 4.9 |
| same first link | 8,170 | 46.2 | 44.5 | 45.2 | 5.0 | 15.5 | 24.8 |
| no twin | 22,153 | 185.4 | 112.9 | 67.0 | 4.2 | 26.8 | 36.0 |
| b./d. deaths lines (year pages) | 4,026 | 13.5 | 24.3 | 26.8 | 5.8 | 14.3 | 6.6 |

**What this shows.** A twin's description is already nearly free: 1.5-2 bits per line, because the match model
locks on after the name. A twin line costs ~21 bits, about 60 % of its window price, and the name is most of that
(~14 bits). Lines with no twin cost 67 bits, 1.6x their window price. The window rate therefore overstates twin
costs, as the panel said.

**Kill test (pre-registered, calibrated):** deletable day lines 24.7 KB + b./d. after-date 9.6 KB = **34.3 KB;
34.3 - 11 = 23.3 KB < 25 KB, so J008 is KILLED.** Uncalibrated cold costs give 36.5 - 11 = 25.5 KB, right at the
line. Neither number includes:
* the damage to kept lines (the panel's 10-20 KB: in-sample memorised continuations broken at ~9.8k deletion points);
* the b./d. pointer (~1.5-2 KB);
* the cost of re-injection into the model histories.

The realistic net is ~0-12 KB, well below the bar.

**J006 cross-check with real costs.** An expert that made the date and the name free on every rank-0 hit would
save:
* day twins of all classes: 443 kbit cold = 55.4 KB; × 0.954 warm/cold, × 0.746 rank-0 rate, × 0.6 capture
  = 23.6 KB;
* the b./d. names: 4.1 KB.

That is 27.7 KB, still below 30 KB, and it is already generous: it assumes the whole name cost is saved, not the
6.7 bits of slot 14. **J006 stays killed.**

## 5. Verdict and what is left
Both ideas are killed. The calendar twins are real: 9.8k deletable day lines, 22k twins of any kind, rank-0 for 75 %.
But the leader already pays only ~21 bits for a twin line: ~5 for the date, ~14 for the name, ~2 for the
description. The prize is small because the line count is small, not because the pointer is expensive (rank-0 holds
for 75 %). The same ceiling applies to **any** calendar-twin scheme: 9.8k deletable lines × 21 bits = 25.9 KB cold
(24.7 KB warm-calibrated) is the whole prize for exact day-page twins.

One fact for others: **no-twin day lines cost 67 bits** (185 KB cold over 22k lines, about half the day-page
cost). If anything in this block is worth attacking, it is those, not the twins.

## Jobs
* 18826770: crash, unicode digit.
* 18826836: titles were dictionary-coded, mapping failed.
* 18826895: off-by-one in the rank mapping.
* 18826935: `diag_order.py`.
* 18826954: count job.
* 18827017: `prep_slice.py`.
* 18827067: final count with the deletable set.
* **18827049: cold-slice L1 dump, 5.9 core-h.**
* 18827916, 18827937, 18828552, 18828787: dump_cost runs (debugging, interim, final).

Total ≈ 6.0 core-h ≈ 0.38 GPU-h eq, under the 8 core-h cap.
