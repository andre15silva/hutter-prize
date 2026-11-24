# Slot 43 — offline SEMCACHE replay: what better cache SEARCH can gain inside 10 GB / 50 h

Claimed 2026-11-24 UTC. Branch `exp/43-cache-replay` (worktree `$HP_WORK/wt/43`, branched from `exp/24-build`),
runs `$HP_RUNS/43-replay/`. Budget ≤ 150 CPU core-h on 2026-259, no GPU. Offline only: no coder change, no full run.
Slot 42 ports EG2's in-limit subset into the coder at the same time; this slot does not touch its branch or files.

## Question
Literature review idea 2b–d and 12 (`docs/notes/41-litreview/retrieval.md`): a compact learned index, post-norm keys,
a second key on layer 12, per-neighbour weighting and search skipping. All are bounded by one measurement: replay
SEMCACHE offline on dumped keys and compare search rules at equal scoring.

## Method
1. Dump build `43-semdump` (`-DL1_SEMDUMP=1`, p2l2x20 container): per looked-up byte the int8 key, the raw last-MLP
   read, the layer-12 mixer read and the final read (fp16), the transformer's path masses for the true byte, the
   engine's fresh neighbours and readout; per stream byte the live/lookup/store flags and the coder's bit
   probabilities. One L1 run from the stream start to 19.9 % (the whole SEMCACHE history; no warm-up shortcut).
2. C++ replay: reproduce the engine's neighbour lists exactly (control), then the arms.
3. Coded cost through two proxies: P-tf (online bitwise mixer of the transformer with the cache readouts,
   calibrated against real L1 deltas of earlier SEMCACHE geometry runs) and P-fin (the same mixer on top of the
   coder's own final bit probabilities: residual information over the deployed coder).
4. Full-stream ΔS, RAM per entry, µs per lookup; pre-registered kill lines in `board/log.md`.

## Status
* build 18454655 submitted
