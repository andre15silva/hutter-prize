# Slot 80 (main line): QAT bundle, Muon wd 0 + Quant-Noise, then slot 40's finish

## Approach
One full-scale p2l2x20-recipe QAT run (20 epochs from parent2) carrying the two small add-ons that were each too
small to justify a run of their own: Muon weight decay 0 in QAT (slot 46) and Quant-Noise rows in float over the
first 60 % of QAT (slot 73). A second arm with wd 0 alone gives the attribution. If the bundle passes its kill line,
slot 40's finish (freeze the oscillating codes 1 epoch, then 1 epoch of upstream's 07_fp32 stage) is applied exactly
as for stk1, scored against stk1, and its L1 slope measured on 10 % of the stream.

## Kill line (pre-registered in board/log.md, 2026-11-30)
ΔS vs p2l2x20 > −30 KB at s = 0.5 (strict CE, real NP2 container bytes ×2).

## Code and runs
Branch `exp/80-qat-bundle` (worktree `$HP_WORK/wt/80`); arms `$HP_WORK/runs/04-qgap/full/arms/b80{qw,w}`;
finish, slope and logs `$HP_WORK/runs/80-bundle/`. Note: docs/notes/80-qat-bundle.md.
