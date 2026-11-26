# Slot 50 — assemble the combined candidate (best transformer container + best in-limit CPU switches)

Claimed 2026-11-25T10:20Z. Branch `exp/50-combined` (worktree `$HP_WORK/wt/50`, from `exp/42-eg2-port@c94d7a2`).
Runs `$HP_RUNS/50-combined/`, builds `$HP_WORK/builds/50-*`. Note `docs/notes/50-combined.md`.
Budget ≤ 15 GPU-h and ≤ 150 CPU core-h, account berzelius-2026-259. No full compress run (the lead launches it).

## What
1. Transformer: m46d3x20 (slot 46) if it passes ΔS ≤ −30 KB vs p2l2x20 at s = 0.765 (a gain at 0.765 and 0.5); then
   stkC = slot 40's finish recipe (freeze ≥ 2-flip codes from its own e15–e20, 1 epoch; 1 epoch of 07_fp32) on it,
   scored with strict CE, real NP2 bytes and an L1 10 % slope run. Otherwise stk1 (slot 40).
2. CPU: slot 42's switches (HP42_BITL_NORESET, HP42_SEM_WIDE, HP42_SEM_L12[_HALF]); best ΔS with predicted time
   ≤ 54.02 h (54.52 − 0.5 margin) and peak RSS ≤ 9.79 GiB over the whole run. Interaction with the container checked
   on the L1 10 % prefix.
3. Release comp9 of the combination; control build (no switches, p2l2x20 container) must reproduce cdafa56c….
4. Hand-off to the lead: comp9 path, sha256, size, predicted S with band, time, RSS.

## Status
* 2026-11-25T10:20Z claimed; pre-registration in board/log.md.
* 2026-11-25T12:00Z transformer = stk1 (m46d3x20 failed its gate; stkC not trained). 15:55Z / 16:10Z interaction runs:
  additive (≤ 4 %).
* 2026-11-26T02:45Z **done**: hand-off = stk1 + #5 + #2-half, `$HP_WORK/builds/50-rel-stk1-b5h/comp9` 3,784,024 B
  (ec66fb5c…); predicted S 93,081,000 [93,038,000 … 93,116,000], ≈ 51.5 h, 9.78 GiB. Full run launched by the lead
  (18483831 → 18483832). CPU 45.7 core-h, GPU 0. Note docs/notes/50-combined.md.
