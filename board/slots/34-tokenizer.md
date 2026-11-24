# Slot 34 — tokenizer / vocabulary screen for the transformer (main line)

Claimed 2026-11-24T02:35Z by slot 34. Branch `exp/34-tokenizer` (worktree `$HP_WORK/wt/34`, based on `exp/33-scaling-ladder`),
code `harness/slot34/`, runs `$HP_WORK/runs/34-tok/`. Budget: gate ≤ 50 CPU core-h (no GPU); ladder screen (only if the
gate passes) ≤ 80 GPU-h on berzelius-2026-259.

## Claim
Decide with a calibrated prediction whether changing the transformer's unit (today: one token per coder-stream byte,
alphabet 208, ≈ 0.488 tokens per enwik9 byte) to a multi-byte unit can pay ≥ 0.8 MB of S at equal or fewer shipped
bytes. Freed run time is not credited (slot 28: params are byte-bound; no buyer for hours).

## What it deliberately does not assume
* That fewer rows per byte means fewer bits per byte (slot 22's sepfold proxy: the equal-steps advantage fades with training).
* That the literature's BPE-vs-byte comparisons (equal FLOPs, few epochs, no PPMd prior) transfer to a 9 M-param model
  trained ~700 epochs in-sample with a PPMd prior and a CM coder behind it.
* That the CM coder can take token probabilities: it is checked in compressor/ what the interface needs.

## Plan
1. Paper/CPU gate: coder interface; upside bound by the cheapest honest measurement; vocabulary tables priced ×2.
   Kill line pre-registered in board/log.md before any measurement.
2. Ladder screen from scratch (slot 33 runner, lr 5e-4, 2 seeds, matched control, per-enwik9-byte normalisation) only
   if the gate passes.

## Outcome (2026-11-24T06:00Z): gate FAILED, no-go, no GPU used
* Pre-registered CPU gate: at equal parameters, U1 (one row per dictionary code + local head) is +1.22 % bits/byte vs
  the byte unit at S2 E32 (2 seeds, spread 0.24 %) → ΔS ≈ −0.70 MB against a +0.30 MB kill line. The gap grows with size
  (+0.21 / +1.22 / +1.41 % at 237 k / 502 k / 866 k) and with training (E8 ≈ 0).
* Post hoc, the best variant (2-layer local head) is still +0.52 % (≈ −0.24 MB). Flat vocabularies are dead on table
  bytes (top 1,024 codes: −8.4 % rows for 0.37–0.58 MB of S).
* CPU 59.3 core-h (9.3 over budget; a slow-node time-out). Write-up: docs/notes/34-tokenizer.md.
