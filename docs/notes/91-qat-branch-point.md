# Slot 91 (fresh explorer, round 5, theme: training recipe): where QAT branches off the bf16 trajectory

Claim `board/slots/91-qat-branch-point.md`. Code `exp/91-qat-branch-point@7c069be:harness/slot91/` (worktree
`$HP_WORK/wt/91`). No Slurm job: everything below is exact arithmetic on existing logs and checkpoints (login node,
< 0.5 core-h). GPU: none used; an optional 1.0–1.2 A100-h ladder check is written but not needed.

## What and why
The bf16 parent is cooled (anneal to 0.025×) and the int4 QAT stage then starts from it. Slot 68 found that late bf16
training buys detail int4 does not keep. If that detail is bought mainly by the cooldown, two recipe changes at no extra
compute could help: (a) branch QAT off the stable (uncooled) phase so the cooldown happens under int4, or (b) re-warm
the QAT less (lower peak LR, the QAT peak today equals the parent's peak, 5e-4) so the int4 model keeps the cooled state.
Ceiling before measuring: part of the 0.069 bits/token parent→int4 gap (3.2 MB).

## Facts read
* Upstream QAT'd from an uncooled parent (b3, constant LR); the main line QATs from cooled parents (recovery; parent2 =
  recovery + 60 epochs, lr 5e-4 annealed 1 → 0.025). Slot 04: parent2 vs recovery keeps ≈ 20 % of its bf16 gain; 20 vs 40
  QAT epochs equal at matched bytes; restarting QAT from the shipped point is worse.
* QAT recipe (chain/06_qat.json): lr 5e-4, cosine_exact 1 → 0.025, no warm-up, the parent's optimizer moments. The peak LR
  of QAT has never been swept, at full scale or on the ladder.

## Measurements
| quantity | value | source |
|---|---|---|
| bf16 re-warm of a cooled parent to lr 5e-4: train loss | 0.938 (step 16) → 0.967 nats (step 80), flat after | parent2 log |
| QAT latent motion (rel. L2) from its start | e1 0.138, e5 0.260, e20 0.344 (10 bf16 epochs at peak: 0.131) | `dist.py`, `codes.py` |
| int4 codes equal to the start's | e1 40 %, e5 34 %, e20 32 % | `codes.py` |
| two QAT runs from different parents (p2l2x20, l2x20) | starts 0.148 apart, 70 % codes equal; ends 0.239 apart, 69 % equal | `codes.py` |
| int4 − bf16 train loss at matched lr multiplier, p2l2x20 | +0.0435 (×0.9–1), +0.0412 (×0.75–0.9), +0.0440 (×0.25–0.5), +0.0473 (×0.06–0.12), +0.0481 (×0.025–0.035) nats | `gapcurve.py` |
| same, l2x20 / l2x40 | +0.0426 → +0.0479 / +0.0394 → +0.0493 | `gapcurve.py` |
| weight-entropy proxy during p2l2x20 | 3.91 MB (step 16), 4.25 MB (lr ×0.98), 3.85 (×0.53), 3.76 MB (end) | QAT log |

## Reading
1. A re-warm to the parent's peak erases the cooled state within ≈ 0.15 epoch, and QAT then moves the weights by a third
   of their norm. The start point is forgotten: QAT from an uncooled branch would end in the same place. Branching early
   only saves the parent's 60 cooldown epochs, ≈ 0.08 doublings of training, ≤ 0.02 MB at slot 68's price.
2. The int4 run gets 80–88 % of the bf16 cooldown gain through its own cosine. The rest (0.005–0.010 nats, i.e. 0.32–0.65
   MB if it were all recoverable) appears while the size term shrinks the weights by ≈ 0.49 MB (≈ 0.98 MB of S); its CE cost
   is ≈ 0.45 MB. That is the λ trade at the S optimum (slot 67), not a lost cooldown. At equal bytes the residual is not
   separable from existing runs and is most likely ≈ 0.
3. With slot 04 (length), 40 (milestone averaging worse), 68 (r 0.2–0.5) and this slot: **the QAT endpoint at matched bytes
   is path-independent**. Start point, length and re-warm do not buy 0.0065 bits/token. A recipe change can reach the bar
   only through a bf16 parent better by ≥ 0.013–0.03 bits/token (r 0.2–0.5), i.e. more than 1–3 doublings of compute.

Verdict: dead at the bar (pre-registered line "≥ 90 % retention" narrowly missed at 80–88 %, the remainder accounted for by
the size term).

## Optional GPU check (not needed; the lead decides)
`harness/slot91/submit91.sh`, k40 rung, slot 68's QAT recipe, ≈ 0.3–0.4 A100-h per arm:
* B1: QAT from the uncooled trunk milestone e0080 (compute-matched to c64), vs slot 66's k40-sc-ctl (from cooled c64);
* B2: QAT from c128 at peak lr 1.25e-4; B3: at 4e-3 (the full-scale ratio of QAT peak to parent peak); both vs 68's k40-c128.
Kill line (board/log.md 2026-12-08T09:25Z): d = ΔCE + 16·Δbytes/(0.765·T), T = 12,458,841; dead if B1 and B2 are each not better
than their references by > 0.003 and B3 is not worse than k40-c128 by > 0.003. Config path CPU-tested.

## Other families considered (pre-claim list)
* Weight-space averaging / soups of same-parent QAT runs: endpoints share only 69 % of codes, so a soup re-rounds ≈ 31 % of
  them (slot 35: re-rounding a QAT net costs +0.072 bits/token; slot 40: milestone averaging +65…+124 KB). Dead by reading.
* Loss weighted by per-token coder pass-through: slot 09's family, 0.05–0.2 MB.
* bf16/QAT compute split: slot 04's 20 vs 40 epochs and this slot's path-independence close it.
* Training-window length vs the coder's streaming positions: slot 92 (killed, nothing mismatched).
* QAT optimiser (Muon vs Adam/sign updates near rounding thresholds): slot 44's optimiser screens; no measured lever.
* Hard-example / capacity-aware reweighting in the last epochs: ≤ 0.1 MB, and taxed by r like slot 68's curriculum.
