# Slot 104 — surprise-aware floor stage for the skip path (idea J126, swarm 2 short list #4)

**Status:** claimed 2026-12-23. Branch `exp/104-skip-path` (worktree `$HP_WORK/wt/104`), runs `$HP_RUNS/104-skip-path/`.
Cap 6 CPU core-h, no GPU, account berzelius-2026-371.

## Idea
Bits whose adaptive-depth logit |z| exceeds tau = 7 skip the mixers, SSE and BITLSTM; the coder takes the gate's
logistic, recalibrated by `floor_stage.h` (contexts: |z| in 0.25 steps above 7 x bit position x side x metablock;
count prior C = 2^12, halving at 2^22), then the SEMCACHE end stages (SemUt for non-sure bits, Treff on the cache
top-1 path; Treff already sees tf, PPMd, FW and the skip flag). The swarm says these bits are 61 % of coded bits but
only ~0.65 % of the cost (~0.55 MB on the full stream), ~90 % of it in ~230k surprise events, and that no measurement
has bounded this path (slot 45's M2 used live mixer-path bits only). Proposal: 2–3 extra causal context bits in the
floor stage's skip cells that concentrate the errors.

## Data (verified from the code, before any job)
* Dump: slot 45's wide per-bit dump, `$HP_RUNS/45-headroom/l1/p2l2x20-wide/l1_bits.bin` (17,022,193,152 B =
  177.3 M records x 96 B, p2l2x20 container, stream positions 50.0–75.16 MB, job 18454882). Record (`l1_dump.h`,
  `-DL1_DUMP_WIDE=1`): u32 pos, u8 bit context (partial byte with leading 1), u8 bit, u8 live, u8 flags
  (b0 adaptive-depth skip, b1 byte-mixer override, b2 BITLSTM applied, b3 fresh layer-1 row), f32 x 9 (final logit
  = the coder's actual split incl. floor + SEMCACHE end stages, m1raw, ppred, pbitl, pfloor, tf, fxcm, PPMd, adaptive
  depth z), i16 x 24 (final-mixer row; stale on skip bits), pad. Every coded bit has a record (forced bits have none).
* Per-byte dump of the same run (`l1_dump.bin`, 24 B/byte, 0–75.16 MB): byte, final cost of the byte, the match
  channel's byte and length as handed to the transformer at the byte's start.
* Second slice (thin, cross-check only): `$HP_RUNS/45-headroom/l1a/p2l2x20-wideA/` (18.93–25.05 MB, 4.1 GB).
* The floor stage on the current best line (`exp/80-qat-bundle`) is byte-identical to the dumped build's.

## Pre-registered test (before any job)
Screen, 1-core sbatch job (`harness/slot104/skip_screen.py`), on skip bits only (flags b0 set, b1 clear) of the
50–75 MB dump. side = sign of the dumped final logit; q = the final's probability of the other side; error = bit != side.
* **Model.** Multiplicative recalibration of the final's own error probability: q' = min(q * r_cell, 0.5), with
  r_cell = (k + a) / (E + a), k = errors and E = sum of q over the cell in the *other* fold (2-fold cross-fit on
  alternate 1-MB blocks of stream position), a in {2, 8, 32} pseudo-errors (shrink to r = 1, i.e. to the final).
  Scored as exact code length of the true bit against the dumped final's code length on the same bits, so the floor
  stage and SEMCACHE/Treff end stages behind it are included.
* **Cells.** base = side x bit position x |final| bin (7–8, 8–9, 9–11, ≥ 11); features, all causal:
  `agr3` number of {tf, fxcm, PPMd} logits on the skip side (0–3); `match` match channel none / agrees / disagrees with
  the skip side (match byte's prefix must equal the bits so far); `agr4` agr3 + match agreeing (0–4); `tfs` side-signed
  tf logit bucket (≤ −2, −2..2, 2..6, 6..10, > 10); `prevc` final cost of the previous byte (< 0.05, < 0.5, < 2, < 6,
  ≥ 6 bits); `since` coded bits since the last bit that cost > 4 bits (0–7, 8–31, 32–255, 256–2047, ≥ 2048 or none);
  `wst` previous byte class (space/newline, ASCII letter/digit, ≥ 0x80, other); `curc` cost so far in this byte
  (< 0.01, < 0.3, < 2, ≥ 2 bits). Arms: base alone (arm0); every single feature and every pair, each with and without
  base; best a per arm reported (3 values; the mild optimism is noted).
* **Primary number.** G = min(C_final, C_arm0) − C_best two-feature arm (cross-fitted), as a fraction of the skip-path
  cost C_skip = C_final on skip bits. Subtracting arm0's own gain (if any) keeps pure hindsight recalibration out of
  the feature credit.
* **Kill line (from the swarm short list):** G < 3 % of C_skip (≈ 15 KB on the full stream) ⇒ J126 closed. Pass ⇒
  describe (not build) the exact prequential C replay with coarsened bins.
* Also reported: skip share of coded bits and of cost, error rate, errors' share of skip cost (verifies the 61 % /
  0.65 % / ~230k numbers), a prequential (online, causal counts from an empty table at 50 MB) score of the best arms
  to show the learning regret, and the same arms on the 18.9–25 MB slice.
* Pass-through: coder bits → S 1:1 (the stage changes only the interval split; no model trajectory changes).
  Full-stream KB = G fraction x (skip cost share of the slice's coded cost) x 85.8 MB payload.

## Result 2026-12-23 — **killed** (screen job 18826801; follow-up diagnostic 18827066 OOM, 18827076)
* Swarm numbers checked: on the primary 50–75 MB slice the skip path is 48.2 % of coded bits and 0.391 % of the cost
  (146,734 bits; 11,454 errors at 11.25 bits, 88 % of the cost); the 61 % / 0.61 % figures hold only on the early
  18.9–25 MB slice. Full stream ≈ 335–525 KB of skip cost, so the 3 % line is ≈ 10–16 KB.
* G (best two-feature arm, base + agr3 + tfs, minus the base-only recalibration) = **0.055 %** of skip cost (± 0.034)
  on the primary slice, 0.595 % (± 0.32) on the early slice, against the 3 % line. **Kill.** ≈ 0.2–3 KB full stream.
  The errors are concentrated but the final is already calibrated on every proposed feature (errors / expected errors
  0.73–1.28 per value).
* Side finding (diagnostic, not pre-registered): on skip bits the deployed floor stage is no better than no floor stage
  (+0.05 % / +2.1 %), and a floor stage that keeps the gate's continuous probability with one learned ratio per
  side × bit position (prequential) would cost −0.66 % / −3.3 % vs the floor output, ≈ 2–10 KB on the full stream,
  zero bytes and time. Exact C change and check in docs/notes/104-skip-path.md §4 (not built).
* Compute: ≈ 0.35 CPU core-h of the 6 allowed; no GPU.
