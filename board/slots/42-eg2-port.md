# Slot 42 — port the in-limit subset of Ex-Girlfriend 2.0 onto p2l2x20 and measure it

_Claimed 2026-11-24T13:20Z. Branch `exp/42-eg2-port` (worktree `$HP_WORK/wt/42`, from `exp/24-build`).
Runs: `$HP_RUNS/42-eg2port/`. Budget ≤ 200 CPU core-h on `berzelius-2026-259`, no GPU._

## What
Ex-Girlfriend 2.0 (Ryan Landay, GPL-3.0-only; LTCB S = 93,040,255) changes only CPU-side settings of cmix-neif 2.0
(slot 37b, `docs/notes/37b-exgirlfriend2.md`). The part that fits the Hutter Prize limits on top of p2l2x20
(S = 93,251,989, ≈ 45.3 reference hours, 9.79 GiB) is ported as compile-time switches:

| switch | EG2 change | expected (37b) |
|---|---|---|
| `HP42_BITL_NORESET` | #5: BITLSTM state not reset every 1,024 bits; zeroed only at a weight-set switch | −2 … −8 KB, 0 h |
| `HP42_SEM_WIDE` | #1a: SEMCACHE search widening only (kFlip 15 = 16 probes, kPre 512, kDedupLog 10); no 63-entry buckets | −30 … −90 KB, +0.6 … +2.3 h, 0 RAM |
| `HP42_SEM_L12` | #2: one more SEMCACHE keyed on transformer layer 12, release geometry (+2.05 GiB from the PPMd pool) | −60 … −150 KB, +1.0 … +3.3 h |

Not ported (do not fit the limits): 63-entry buckets, the third (release-key) cache, fast weights on 12 blocks.

## Plan
1. Lean port on `exp/24-build`; control (all switches off) must reproduce p2l2x20's comp9 sha256 cdafa56c…; record
   which functions lose their PGO profile.
2. Pre-register arms, prefix, conversion and kill lines in `board/log.md`.
3. L1 runs to 29.9 % of the stream (149,819,930 B), one pinned core per arm, one node: control, #5, #5+#1a,
   #5+#1a+#2. Time from exact instruction counts, paging from system time, peak RSS.
4. Report predicted ΔS with band, reference hours, RSS, and whether an L3 compress + decompress is warranted (the lead
   decides; this slot launches no full run).

## Status (2026-11-25T11:00Z)
Read at 29.9 % (job 18454941):
* #5 survives: −8.7 KB, 0 h.
* #1a dies: −46.6 KB for +1.8…2.3 h.
* #2 at release size dies: −104.6 KB for +4.9…6.4 h, and peak RSS above the 10 GiB clamp.
* Half-size #2 arms (b5h, b5wh) are running in job 18474224.

Details in `docs/notes/42-eg2-port.md`.

## Final (2026-11-26T10:00Z)
* **Ships in the combined candidate (lead's decision):** b5h = #5 + half-size layer-12 cache. −97.1 KB
  [−130.6, −71.7], +1.9 … 2.7 reference hours, RSS at the control's level.
* **25 MB prefix round trip: EXACT.**
* **Killed:** #1a (20–26 KB/h) and the full-size layer-12 cache (time, and RSS above the 10 GiB clamp).
* **b5wh** (#5 + #1a + #2-half) is over the time budget.
