# Slot 04 — The quantisation gap (lead)
Claimed: 2026-11-18. Goal: recover part of the 0.060 bits/token (≈3.66 MB transformer-alone) between
the cooled full-precision model (1.3450) and the shipped quantised model (1.4051) at equal or smaller
container size.

## 2026-11-18 — owner: slot-04 agent (branch exp/04-qgap, worktree $HP_WORK/wt/04-qgap)
H3 on the shipped weights measured (activation quantisation costs nothing on the deployed model); matched QAT arms
(control, λ 0, λ ×3, ±15 grid) and a real-parent PTQ decomposition queued behind train-a. Details in board/log.md and
docs/notes/04-quantisation-gap.md.
