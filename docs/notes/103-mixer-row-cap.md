# Slot 103 — layer-0 mixer row cap (J062): pooling is real, flushing it costs bytes; CLOSED

Idea J062 of the Dec 23 swarm. Parent: the slot 80 candidate (source `c94d7a2`, b80w_fin container). Build
`103-l1-rowcap` (job 18826771, rev 7a58d3e, `-DHP103=1`; the run-time switch `HP103_ARM` picks the arm, so control
and arms are one binary). Runs `$HP_WORK/runs/103-rowcap/` (analysis: `harness/slot103/analyze103.py`, output
`runs/103-rowcap/analysis.txt`).

## Code path, verified on the candidate source
* `Mixer::GetContextData` (src/mixer/mixer.cpp): `limit = 10000`; a context not in the map once it holds 10,000 rows
  resolves to `context_base_`; rows are never freed; a new row starts at zero (`arena::Row` zero-fills).
* `Mixer::Prime()` is called for the 20 layer-0 mixers only in the non-skip branch of `Predictor::Predict`
  (predictor.cpp ≈ l.648); adaptive-depth skips and char-rate-forced bits call `PerceiveSkip()` (≈ l.1860) and never
  touch the map. `adaptive_depth::MetaOff()` is `constexpr false`. So the red team was right that the swarm's replica
  counted the wrong bits; the counters below count `Prime()` calls only.
* The step clocks already reset at the text-start end (`TextStartByte` → `MetalrBlockEnde` on `TaFertig`). Arms A/A'
  flush at that same byte (stream offset 15,282,095), i.e. just before the first article byte.

## Counters (control, job 18827598, same binary, to 20,042,800 B; bytes identical to job 18637116 at 401 checkpoints)
Zones: metadata 0–13,023,914; text start –15,282,095; articles –18,930,000; articles 18.93–20.04 MB. Non-skipped bits
per mixer: 42.1 M / 8.78 M / 11.3 M / 2.35 M. Pooled share of non-skipped bits (`Prime()` resolving to
`context_base_`):

| mixer (context) | cap reached at (stream B) | metadata | text start | articles | **articles, both zones** |
|---|---:|---:|---:|---:|---:|
| 0 mx9 | 21,611 | 0.566 | 0.593 | 0.464 / 0.614 | **0.490** |
| 1 mx10 | 88,477 | 0.220 | 0.648 | 0.661 / 0.731 | **0.673** |
| 5 mx19cxt | 14,855,066 | 0 | 0.008 | 0.323 / 0.481 | **0.350** |
| 9 wordscxt | 13,528,792 | 0 | 0.009 | 0.176 / 0.269 | **0.192** |
| 11 mx5 | 15,444,542 | 0 | 0 | 0.014 / 0.136 | 0.035 |
| 12 mx6 | 15,269,814 | 0 | 0 | 0.050 / 0.044 | 0.049 |
| 14 mx8 | 15,766,842 | 0 | 0 | 0.004 / 0.095 | 0.020 |
| 16 mx16 | 78,484 | 0.288 | 0.642 | 0.709 / 0.723 | **0.712** |
| 17 mx14 | 371,853 | 0.410 | 0.854 | 0.900 / 0.961 | **0.910** |
| 18 mx15 | 371,764 | 0.422 | 0.847 | 0.892 / 0.939 | **0.900** |
| other 10 layer-0 mixers | never (≤ 9,623 rows at 20 MB) | 0 | 0 | 0 | 0 |

**K1 holds**: 7 of 20 layer-0 mixers have ≥ 10 % of their non-skipped article bits on the pooled row (mx14/mx15
≈ 90 %, mx16/mx10 ≈ 70 %, mx9 49 %). The swarm proposer's numbers for mx10/mx14/mx16 (72 / 91 / 66–69 %) and fill
points (83 KB / 368 KB) are close to the measured ones after all: the skip changes which bits count but not the result.
The two layer-1 mixers never pool.

## Arms (job 18826772, three runs on one node; killed at its 2:45 limit, exact to the last checkpoint reached)
The node was loaded (cycles 1.6–1.8× those of job 18637116 at equal instructions), so the runs reached 21.35–22.1 MB,
not the planned stop (which I had also mis-set: STOP_PCT=5 rounds to 24,552,430, not 25,053,500). The arms' exit dumps
were lost with the kill; the control's counters come from the separate control run above. Bytes before the flush are
identical in all three runs (control = reference at 465 checkpoints).

Δ out_bytes vs control (B), cumulative from the flush at 15.28 MB:

| stream offset | 15.73 | 16.74 | 17.74 | 18.74 | 19.74 | 20.74 | 21.35 MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (flush, clone pooled row) | +44 | +140 | +242 | +299 | +399 | +450 | +481 |
| A' (flush, zero rows) | +18 | +79 | +147 | +202 | +284 | +347 | +402 |

* **K2 slice** (18,940,446–21,345,582, control 301,989 B): A **+167 B (+0.055 %)**, A' +188 B (+0.062 %). The kill
  line needed ≤ −60 B (−0.02 %). **K2 fails → CLOSED.** The loss grows steadily (≈ +70 B/MB for A, no sign of turning),
  so the 2.4 MB shortfall of the slice cannot change the verdict.
* S-equivalent, pass-through 1.0 (Δ articles per MB × 482 MB): A **+37.9 KB worse**, A' +31.7 KB worse.
* Instructions in the articles: +0.00 % for both arms; cycles are node noise here (+1 % / +18 %).

## Why it fails (reading, not measured separately)
Flushing most likely does not de-pool for long: mx14/mx15/mx16/mx10 have far more than 10,000 live contexts in text, so
the map should refill within a few hundred KB and the pooled share return (not measured: the arms' counter dumps were
lost with the time-out) (mixers 11/14, not flushed, hit the cap on their own in the first
0.5 MB of articles). The flush only swaps which 10,000 contexts own a row — the first ones after 15.28 MB instead of
the first ones of the stream — and throws away rows trained over 15 MB (incl. the text start). Cloning the pooled row instead of starting at zero
makes it worse, not better (A is ≈ 80 B behind A' by 21 MB). What would de-pool is more rows (arms B/C), which the RAM budget
(9.78 GiB peak) rules out, or a different row-assignment rule (e.g. evict rows with few hits, or hash contexts into a
fixed 10,000-row table so every context gets a shared-but-specific row). Neither is bounded by this test; a
hashed-table variant is the only cheap follow-up (RAM-neutral) and has no measurement behind it.
