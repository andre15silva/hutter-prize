# Slot 91 — where QAT branches off the bf16 trajectory (round 5, theme: training recipe)

## Approach
Today a bf16 parent is trained to the end of its schedule (including its learning-rate cooldown) and the int4 QAT
stage then starts from that finished parent. Slot 68 measured that the bf16–int4 gap grows with training length:
late bf16 training buys memorised detail that int4 does not keep. The cooldown is where a WSD-style run converts
most of its progress into memorised detail. Hypothesis: at the same total compute, branching QAT off the bf16
*stable phase* (before the cooldown), so that the cooldown happens under the int4 constraint, or moving a share of the
bf16 epochs into a longer int4-aware stage, gives a better int4 model at the same container bytes.

## What I deliberately do not assume
* That the best int4 model comes from the best bf16 model (the parent's cooldown may be spent on detail int4 drops).
* That the QAT stage's own schedule (warm-up, peak LR, decay) is right for a parent that has not cooled down.
* That the compute split between bf16 and QAT that exists today was chosen by measurement.
* That a ladder-scale result transfers to full scale without a calibration (slot 71: short runs flatter some designs).

## Falsifying experiment (≤ 10 % of budget)
First, read what exists: trunk/stable-phase checkpoints, parents with and without cooldown, and any QAT run started
from a non-final parent (exact CE numbers from `$HP_WORK/runs/`). On CPU: compute the int4 round-to-nearest damage
(eval0, before any QAT) and the final QAT gap for every (parent, QAT) pair that already exists. Kill line: if
existing runs already contain a QAT-from-pre-cooldown arm, or if the cooldown's bf16 gain survives QAT at ≥ 90 %
(i.e. the gap does not come from the cooldown), the family is dead (< 0.1 MB). Otherwise, write a ≤ 6 GPU-h ladder
script with a pre-registered kill line.

## Untried families (from my pre-claim list)
1. Weight-space averaging / model soups of same-parent QAT arms (milestone averaging already killed by slot 40).
2. Loss weighted by per-token coder pass-through (close to slot 09's claim; 0.05–0.2 MB).
3. Optimiser of the int4 stage (Muon vs sign/Adam updates near rounding thresholds), LR/batch retune.
4. Training window length vs the coder's streaming positions (taken by slot 92).
5. Hard-example / capacity-aware reweighting in the last epochs.

## 2026-12-08T09:30Z — result: DEAD at the bar (exact arithmetic on existing runs, no job)
Re-warm erases a cooled start in ≈ 0.15 epoch; QAT moves the weights 34 % (rel. L2) and keeps 32 % of the start's codes;
int4 retains 80–88 % of the bf16 cooldown gain and the rest is the size term's byte trade. The QAT endpoint at matched
bytes is path-independent. Notes: docs/notes/91-qat-branch-point.md. Optional ladder check (≈ 1 A100-h) in
`exp/91-qat-branch-point:harness/slot91/submit91.sh`, not requested as needed.
