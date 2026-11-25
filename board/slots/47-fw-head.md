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

## Status 2026-11-25T07:50Z — done (both ideas killed at the coder)
* fwrep reproduces the engine's FW head (1e-7 bits/token on 10^6 updates); the FW47 build is output-neutral.
* Idea 2: replay best dg 1e-6 (−0.0002 A19 / −0.0005 B150; killed on the replay line). Post hoc L1 10 %: the engine's
  head and static mixture improve (−0.0137 / −0.00126) but the coder is **+176 B** (≈ +2.3 KB extrapolated). κ flat.
* Idea 1: chunked updates keep ~100 % (b ≤ 256), 98 % (1024). Fine-tune through the head: in-sample edge = lr effect
  (A at 2× lr overtakes B); at the coder B − A = +1,126 B over the slice. Killed.
* Lesson: the static 2-way mixture proxy does not predict coder gains for the FW head; use L1.
* Compute ≈ 60 CPU core-h, 2.72 GPU-h. Note: docs/notes/47-fw-head.md.
