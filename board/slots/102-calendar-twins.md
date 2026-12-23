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

## Status
Kill lines pushed before any job.
