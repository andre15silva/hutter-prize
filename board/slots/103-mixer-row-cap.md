# Slot 103 — layer-0 mixer row cap (10,000 rows, then everything pools)

Idea J062 of the Dec 23 idea swarm (docs/notes/100-idea-swarm-2/README.md §2 item 3; triage.json id J062). Parent:
the slot 80 candidate (b80w_fin container + the combined candidate's CPU changes, source `c94d7a2`, switches
`HP42_BITL_NORESET HP42_SEM_L12 HP42_SEM_L12_HALF`, S = 92,961,110).

## Approach
`Mixer::GetContextData` (src/mixer/mixer.cpp) gives a new context its own weight row only while the map holds fewer
than 10,000 rows; after that every new context reads and trains `context_base_` (one pooled row) and rows are never
freed. The swarm's 72–91 % pooled share counted every bit; in the leader only non-skipped bits call `Prime()` (skipped
and char-rate-forced bits call `PerceiveSkip()` and never touch the map), so the real share is unknown.

One instrumented build (switch `HP103=1`, behaviour chosen at run time by `HP103_ARM`, so the default build is
unchanged):
* **Counters** (every arm): per mixer and zone, `Prime()` calls (= non-skipped bits), how many of them resolve to the
  pooled row, rows created, map size at each zone end, stream offset where the map first reached the cap. Zones:
  metadata block (to the block end), text start (to the last byte of the text start, `TaFertig`), articles before
  18.93 MB, articles 18.93 MB on.
* **Arm A** (`HP103_ARM=1`): at the last byte of the text start (the byte where the grammar zone opens and the step
  clocks already reset, i.e. just before the first article byte), every layer-0 mixer whose map is at the cap moves
  its 10,000 rows to a free list and clears its map; new contexts take a row from that list (cap unchanged, no new
  RAM) initialised as a copy of the trained pooled row `context_base_` (weights and cascade weights). Mixers below the
  cap are left alone (no pooling to undo; flushing them would only lose trained rows).
* **Arm A'** (`HP103_ARM=2`, attribution only, not part of the kill line): the same flush, new rows start at zero as
  today.
* **Control** (`HP103_ARM=0`): the same binary; its checkpoint bytes must equal those of build `88-l1-cand` (job
  18637116), which checks that the counters change nothing.

All three in one L1 job (`harness/slot103/l1run103.sbatch`, each on its own pinned core, unpacked image) to the 5 %
window end, 25,053,500 stream bytes.

## Kill line (pre-registered 2026-12-23, before any job; from the swarm short list)
* **K1:** in the control, the pooled share of non-skipped article bits (`Prime()` calls of the two article zones
  that resolve to `context_base_`) is < 10 % in every one of the 20 layer-0 mixers ⇒ closed.
* **K2:** arm A is not better than the control by ≥ 0.02 % of the control's coded bytes on the article slice
  18.93–25.05 MB (out_bytes difference between the first checkpoint ≥ 18,930,000 and the 25,053,500 stop) ⇒ closed.
* Pass (both hold) ⇒ propose a 10 % run (control, A, A') with a run-time estimate; not launched by this slot. The
  BITLSTM refit waits until after a 10 % pass.
* S-equivalent reported with pass-through 1.0 (L1 measures coded bytes): Δ metadata + Δ text start + Δ articles per
  MB × 482 MB (slot 36's form; ignores a late sign change).
* Cap: 24 CPU core-h, no GPU, account berzelius-2026-371.

## Code and runs
Branch `exp/103-mixer-row-cap` (worktree `$HP_WORK/wt/103`, from `c94d7a2`), code `compressor/src/hp103.h` and the
`#if HP103` blocks, job script `harness/slot103/`, runs `$HP_WORK/runs/103-rowcap/`.

## Status
2026-12-23: claimed; kill line registered.
2026-12-23: build `103-l1-rowcap` job 18826771 (ltbuild, rev 7a58d3e, b80w_fin container, `-DHP103=1`); L1 job 18826772
(`harness/slot103/l1run103.sbatch`, -c 6, ctl/A/A' to 25,053,500 B), runs `$HP_WORK/runs/103-rowcap/l1/`.
