# Slot 102: calendar day<->year twins (swarm 2 ideas J008 and J006; substitutes, at most one banks)

**Claimed 2026-12-23.** Source: `docs/notes/100-idea-swarm-2/README.md` §2 item 2, `triage.json` rows J008/J006.
Cap 8 CPU core-h, no GPU.

## Idea
Day pages ("May 17") and year pages ("1575") list the same dated facts with the key swapped; KalKey
(`order_codec.h`) codes all year pages (group 0) before any day page (group 4).
* **J008** deletes exact-render second copies from the coder stream and re-renders them in the decoder.
* **J006** adds a final-stage CPU expert that predicts the second copy from the first.

## First test (one CPU sbatch job, ~1-2 core-h)
`harness/explore102/twins.py`, which reuses slot 76's `list_items.py` parsing:
1. On raw enwik9, parse the calendar pages: year pages by section (events/births/deaths) and day pages. Emit
   exact-render day<->year pairs (the day line equals the year line with `[[Month D]]` replaced by `[[Y]]`), and the
   looser classes (same rest after normalising separators and b./born, same first link). Also emit b./d.
   year<->year pairs, where a deaths line on Y2 is the render of a births line on B with `(d. [[Y2]])`. Use only
   pairs whose first copy comes earlier in the stream.
2. Map every list line to its bytes in the real coder stream (`runs/45-headroom/stream_full.bin`, pages split at
   the page anchor, k-th `*` line of the raw page = k-th `*` line of the stream page). Report the stream bytes per
   KalKey group.
3. J006's analytic bound: (6.7 bits, slot 14's cost of a seen link target, + the empirical entropy of the year
   delta between consecutive day-page entries) x the number of rank-0 hits x 0.6.
4. Cost of the deletable lines. **No per-byte dump covers the block.** Slot 24's ship dump stops at 149.8 MB, the
   block starts at about 294 MB, and the L1 harness has no start offset. A warm L1_DUMP to 304 MB is about 30 h x 2
   cores = 60 core-h, far over the cap. So step 4 prices the lines from the leader's exact window costs
   (`upstream/cmix-neif-2.0/doc/stream_rate.tsv`, 0.1 % windows) in two ways:
   * (a) uniform window rate;
   * (b) the "list-only" rate: the window's whole cost charged to its `*` list-line bytes, with headings, templates
     and prose free. This is an upper bound on the cost of list lines.

## Kill lines (pre-registered, from the short list)
* **J008:** kill if (cost of the deletable lines) - 11 KB < 25 KB. The cost here is the upper-bound price (b),
  because the dump is not affordable. If (b) passes but (a) fails, I report the uncertainty and the cost of a real
  dump rather than call it a pass.
* **J006:** kill if the analytic bound is < 30 KB.
* If one passes: scope the implementation (decoder code bytes, risk) and report, without building it.

## Amendment before the cost run (2026-12-23, after the count job, before any dump)
The count job (18826954) gives J006's bound of **14.7 KB, which is below 30 KB, so J006 is KILLED**. Details in the
results section below. The window-priced cost of the J008 candidates is well above the kill line, so step 4 needs
real per-byte costs. A warm dump to 304 MB is out of the cap, so I use a **cold slice** instead:
* build `09-ord` (slot 09: leader tree, `-DL1_HARNESS=1 -DL1_DUMP=1 -DL1_SHUF=1`);
* `L1_ORDER_IN` moves the 3,417-page calendar block (leader ranks 143,227-146,643, stream 294,233,842-304,323,757,
  10.09 MB) to the front of the ordered units (`harness/explore102/prep_slice.py`);
* the run stops at 29,022,714 (block end), with 2 cores and ~2.5 h.

Known biases:
* (i) cold history: the person articles have not been seen yet;
* (ii) the BITLSTM weight-slot switch and the tf1 prompt block are keyed to page count 143,227, so the moved block
  runs on the article slot.

Both are expected to raise costs. **Calibration:** I scale the slice's cost of the deletable lines by the ratio
warm/cold of the same pages. Warm = the leader's exact window costs over the day-page group (stream_rate.tsv),
cold = the dump over the same bytes. The kill line is unchanged: J008 dies if the calibrated cost of the deletable
lines minus 11 KB is below 25 KB. The deletable set is the most generous rule-renderable one:
* exact day<->year renders, plus "rest"-class lines (same text after the date link; only the `*`/separator spacing
  differs, rendered from a per-page style), both kept only where a year-sorted merge reproduces their position;
* plus the b./d. year<->year deaths lines after their date link.

## Status 2026-12-23: both KILLED (details in `docs/notes/102-calendar-twins.md`)
* **J006:** the analytic bound is 14.7 KB (16.7 KB with b./d.), below 30 KB. The cross-check with the real dump
  costs (date + name made free on every rank-0 twin) gives at most 27.7 KB.
* **J008:** the deletable lines (9,831 day lines + 4,026 b./d. deaths lines after the date) cost 34.3 KB
  (calibrated cold-slice dump, job 18827049). 34.3 - 11 = 23.3 KB < 25 KB, so it is killed, before ~10-20 KB of
  memorisation damage. A twin line costs ~21 bits: ~5 for the date, ~14 for the name, ~1.5 for the description.
* Compute: ≈ 6.0 CPU core-h (0.38 GPU-h eq).
