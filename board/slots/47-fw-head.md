# Slot 47 — the coder's online fast-weight (FW) head: rule upgrade and training through it

Claimed 2026-11-25 UTC. Branch `exp/47-fw-head` (worktree `$HP_WORK/wt/47`, from `baseline/cmix-neif-2.0`),
code `harness/fwhead/`, runs `$HP_WORK/runs/47-fw-head/`. Budget ≤ 80 CPU core-h, ≤ 12 GPU-h (2026-259).
Note: docs/notes/47-fw-head.md. Source: ideas 1 and 2 of docs/notes/41-litreview/nncompress.md §(b).

## Claim
1. (idea 2, CPU) Upgrade the FW head's online rule: (a) lazy global decay of ΔW, (b) RMS-scaled per-column decay
   toward the trained point, (c) κ floor/schedule for the late stream. Kill: no arm ≤ −0.0003 bits/token on both
   replay slices A19 and B150.
2. (idea 1, CPU first) How much of the head's value survives a chunked update (b = 16/64/256)? Only if ≥ 50 % at
   b = 64: a 2–4 GPU-h ladder-style fine-tune from p2l2x20, CE vs CE + β·CE(mix(p_main, p_FW)).

Not overlapping: slot 42 (EG2 port incl. BITLSTM/cache), 43 (cache replay), 46 (mixed-precision QAT).
