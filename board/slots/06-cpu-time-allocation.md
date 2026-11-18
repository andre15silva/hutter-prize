# Slot 06 — spending run time where it buys the most bytes (CPU side, lever D)
Claimed: 2026-11-18. Branch `exp/06-cpu-alloc` (from `exp/02-l1-harness`), worktree `$HP_WORK/wt/06-cpu-alloc`.
Goal: marginal KB per CPU-hour of scaling the high-average CPU components up (BITLSTM learning, SEMCACHE
lookup/store thresholds, search depth and followers, adaptive depth) and the low-rate ones down (fxcm text
model in article text, fast-weight head), with L1 runs (exact bytes, time from instruction deltas x profile
IPC). Constraint: memory-neutral (RSS is at 9.77 GiB of 10). Notes: `docs/notes/06-cpu-alloc.md`.
Not covered: transformer size (slot 05), weights (slots 03/04).
