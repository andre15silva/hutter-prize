# Slot 51 — low-bit wide transformer (fewer bits per weight, more weights, same bytes)

_2026-11-25, fresh explorer. Branch `exp/51-lowbit-wide` (worktree `$HP_WORK/wt/51`, from `exp/46-mixed-precision` for slot
04/46's QAT arm harness `harness/gpu/qgap/qarm.sh`). Arms `$HP_WORK/runs/04-qgap/full/arms/s51{t1,q3}`. Pre-registrations:
board/log.md 2026-11-25 (slot 51 entries)._

## Question
At a fixed container size, can a transformer with ternary (or 2-bit) weights and 2–4× more of them beat today's int4 model
at ≈ 3.0 stored bits per weight? Run time would be paid by low-bit lookup-table kernels; batch-1 inference streams
the weights from L3, so time per row tracks weight bytes more than weight count.

## Paper check (from measured full-scale L0 points; no new compute)
Uniform-λ 20-epoch frontier at N = 9.24 M (same parent): l1x20 1.402242 @ 3.450 b/w, l2x20 1.413412 @ 3.032, l3x20
1.426297 @ 2.816, sgn2 1.46001 @ 2.574 (0.0167 above the frontier). Slope dCE/db: −0.027, −0.060, ≈ −0.070 bits/token per
bit/weight — convex. At fixed bytes the optimum has b·|dCE/db| = β (elasticity per e-fold of N). At 3.0 b/w
b·|g'| ≈ 0.12–0.18 against β = 0.124 (slot 28; MC p50 0.165): today's rate is at the optimum; below 2.8 b/w b·|g'| ≥ 0.18 > β.
The weak point was the extrapolation below 2.57 b/w with an int4 grid; a native ternary grid had not been measured.

## Measurement 1: ternary at equal N (s51t1, job 18477258, ≈ 1.25 GPU-h) — killed
m46ctl recipe (parent2, λ 5.4e-9, SCALE_STEPS 64, 5-epoch plan) with QMAX = 1 on every weight quantizer, stopped after
epoch 1 and compared with m46ctl at the same steps.

| step | 16 | 64 | 128 | 224 | 320 | 432 | 528 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train-loss gap vs m46ctl (bits/token) | +3.35 | +1.03 | +0.97 | +0.89 | +0.77 | +0.66 | +0.60 |

* Epoch-1 mean train bits 2.3955 vs 1.4980; end-of-epoch gap +0.604. Size proxy 1.10 MB (0.95 b/w, the size term zeroes
  most codes) vs 4.24 MB: R = 3.84.
* Pre-registered kill line 0.306·ln R + 0.05 = 0.462 (p95 elasticity plus a recovery allowance): exceeded ⇒ dead.
  Alive line 0.124·ln R = 0.167.
* Equal-N bytes view: ΔS ≈ +21.9 MB (s = 0.765). To pay, the 3.84×-wider ternary model would need the gap to recover to
  ≲ 0.2 and β ≥ 0.2 sustained over 1.35 e-folds, plus ≈ +10 h for the wider attention/KDA.

## Measurement 2: uniform ±3 (s51q3, jobs 18477336 + 18477635, ≈ 3.4 GPU-h) — between the lines, closed on meaning
Same recipe, QMAX = 3 on every weight quantizer. Epoch 1 ended between the lines on the end-of-epoch gap, so it ran on
once, to the end of epoch 3 (the pre-registered continuation).

| epoch | arm train bits | m46ctl | Δ (epoch mean) | per-step gap at epoch end | size proxy arm / ctl (B) |
|---:|---:|---:|---:|---:|---|
| 1 | 1.7303 | 1.4980 | +0.232 | +0.099 | 2,998,483 / 4,237,792 |
| 2 | 1.5331 | 1.4538 | +0.079 | — | 3,110,786 / 4,261,446 |
| 3 | 1.5107 | 1.4416 | +0.069 | +0.066 (flat since step ≈ 1200) | 3,132,032 / 4,274,104 |

* R = 1.365 at e3: kill 0.145, alive 0.039 ⇒ still between.
* What the number means: ±3 cuts 1.14 MB of container for +0.066 bits/token. The 20-epoch int4+λ frontier makes the same
  cut for ≈ +0.06. A native ±3 grid is therefore not a better quantiser than a higher λ on the int4 grid, so "wider at
  ±3" is "wider at int4 with more λ", which slot 28 found at break-even.
* Wide ±3 at today's bytes, β·ln R − 0.066: −0.027 / −0.015 / +0.029 bits/token at β = 0.124 / 0.165 / 0.306 ⇒ ≈ −1.3 /
  −0.7 / +1.4 MB of S, before ≈ +2 h of wider attention/KDA. Expected value negative ⇒ closed. No wide arm requested.
* Caveat: e3 of a 5-epoch plan, not converged (the 20-epoch control would also move).

## What it would take to ship / what next
Nothing ships from this slot. Uniform low-bit grids are no cheaper per byte than the int4 grid with the size term, and the
size term is already at the bytes/width optimum. If the lead wants the p95 tail tested anyway: function-preserving widen
×1.36 of p2l2x20 (slot 05/28 growth code) + 20-epoch QAT at QMAX 3, ≈ 15–20 GPU-h, kill if dS_proxy > −100 KB vs p2l2x20. The live remnant of the idea is per-group (slot 46: ±3 on the five lowest-loss MLP-down
groups pays ≈ −46 KB at equal N); width reallocation towards those groups is main-line territory (slots 28/46).
