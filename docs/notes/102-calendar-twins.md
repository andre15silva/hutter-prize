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

## 4. J008: cost of the deletable lines (cold slice)
(filled in from the dump below)
