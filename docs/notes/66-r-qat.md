# Slot 66 (fresh explorer): per-weight precision (killed by reading), then QAT retention r of a width change (killed by measurement)

_2026-11-25. Branch `exp/66-r-qat` (worktree `$HP_WORK/wt/66`), code `harness/slot66/` (`arm66.sh` = slot 48's
`arm48.sh` with a parent and d_mlp argument; `r66.py` = the analysis). Runs `$HP_WORK/runs/66-rqat/`. GPU 2.48 GPU-h
(account 2026-259), CPU < 0.1 core-h. Pre-registrations and job ids: board/log.md, slot 66 entries of 2026-11-25._

## 1. First pick: per-weight precision by sensitivity (questions "3.0 bits/weight") — killed by reading
Idea: every weight in a row has the same step; reverse water-filling over per-weight sensitivity (Fisher) plus the
0.254 b/w space-filling loss, coded at KL cost (variational weights + relative-entropy coding) with no side info.
Dead on measurements other slots already made:
* slot 48: the K-FAC diagonal is no guide to which weights can be coarse (PTQ RDO predicts ×1.9 of RTN's loss,
  measured ×4.7); gradient + K-FAC one-step flips go the wrong sign even at 15.6 k flips; REC over all weights costs
  ≈ 340 KB overhead against ≤ 208 KB ideal gain; the large K-FAC-weighted gain (1.46 b/w) needs rotated bases at run
  time (+10–20 h), and the diagonal part (0.118 b/w) measured worse in its free relu² gauge form;
* the transformer is bandwidth-bound on int4 weights, so precision finer than int4 below the row costs hours;
* slot 46: sensitivity-driven precision reallocation keeps 10–13 % after QAT.
Best case ≈ 0.118 b/w × ≤ 0.28 retention ≈ ≤ 75 KB of S.

## 2. Second family: does QAT keep a capacity gap? (questions slot 28's r = 1)
Slot 28 closed the size axis with bf16 prune gaps converted at r = 1, r = (int4 gap after QAT) / (bf16 gap before),
and called r "the decisive unmeasured assumption" (r = 0.6 would have given about −1.1 MB at d ≈ 280). Every other
bf16→QAT transfer measured in the project was far below 1, so r < 1 was plausible.

**Method.** Matched pairs on slot 33's ladder: prune mode ({ctl, p05} = d_mlp ×1 / ×0.5 after 16 fine-tune epochs at
lr 5e-4) on k40 and k20, and the from-scratch cooled pair {ctl.c64, p05.c64} on k40. Each parent gets the project's
QAT recipe (upstream 06_qat, c1 size term, parent's optimiser moments), 12 epochs, at the same price per stored bit as
p2l2x20 (λ = 5.4e-9 × 487.3 M / T_rung). Strict in-sample evaluation of the baked int4 model; bytes = KT code length
of the codes (+ 7.06 bits per row scale). Bits/weight had converged by epoch 6–8 in every arm.

| pair | ΔCE bf16 | ΔCE int4 | **r** | QAT gap ctl / p05 | b/w ctl / p05 |
|---|---:|---:|---:|---:|---:|
| k40 prune | +0.04677 | +0.03788 | **0.810** | +0.0334 / +0.0245 | 3.687 / 3.713 |
| k20 prune | +0.04708 | +0.04025 | **0.855** | +0.0369 / +0.0301 | 3.650 / 3.688 |
| k40 from scratch (E 80) | +0.02774 | +0.02696 | **0.972** | +0.0233 / +0.0225 | 3.673 / 3.703 |

ln-N fit over the prune pairs: r(9.29 M) = 1.07 (r rises with size). On slot 28's full-scale prune gaps, container ×2,
s = 0.765, before freed run time: ×0.5 +1.36 MB (fit) / +0.57 MB (mean r 0.83); ×0.75 +0.50 / +0.14 MB.
**Pre-registered kill line met** (r ≥ 0.75 on every prune pair, no fall with ln N). The k10 pair was not run.

**Reading.**
* The prune-mode r < 1 is healing, not a capacity effect: QAT is 12 more epochs for a damaged arm that is still
  settling. A settled, from-scratch half-width model keeps 97 % of its bf16 gap through QAT.
* At the same λ the smaller model stores +0.03–0.04 b/w more, which also works against shrinking.
* Rung S-proxies favour the half-width model (−9 … −16 % of 2× the control container, even at r = 1) because rung
  gaps are flat in N while full-scale gaps are larger. Size decisions must keep coming from full-scale gaps.
* For slot 64: a reallocated-width prune can expect at most the healing share (r ≈ 0.8–0.85 at rung scale,
  rising toward 1 with size), not a QAT bonus.

## 3. What I would try next
Nothing in either family. Every item on my list died on reading or on this measurement (see the slot file). The size
and precision axes are closed at r ≈ 1 and with the int4 kernel as the binding run-time constraint.
