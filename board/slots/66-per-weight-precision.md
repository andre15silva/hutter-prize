# Slot 66 (fresh explorer): per-weight precision by sensitivity, coded at KL cost

**Approach.** Question the "3.0 bits/weight" of the int4 container. Today every weight in a row is quantised with the
same step; the size term only chooses which code a weight takes, not how precisely it is stored. Rate-distortion
theory says that when weights differ in how much the loss cares about them (Fisher / Hessian diagonal h_i), the
optimal code gives each weight its own precision (reverse water-filling), which saves 0.5·log2(AM(h)/GM(h)) bits per
weight at the same quadratic loss increase, plus the 0.254 bits/weight space-filling loss of scalar quantisation.
Variational training (per-weight posterior N(mu_i, s_i^2), KL penalty priced at 2 copies) with relative-entropy
coding (MIRACLE) realises this without sending the allocation: the decoder only needs the shared prior and a seed.

**Ceiling arithmetic.** 1 bit/weight over ~10 M weights = 1.25 MB per copy = 2.5 MB of S. A plausible 0.1–0.4
bits/weight → 0.25–1.0 MB of S.

**What I deliberately do not assume.** That the int4 grid, per-row scales or the code histogram are the right
container; that QAT co-adaptation erases a gain the quadratic analysis shows (it is a risk to measure, not a fact);
that inference must use int4 weights (a finer grid costs time, which is priced, not forbidden).

**Falsifying experiment (CPU, cheap).** On the shipped / best QAT checkpoint, measure the diagonal Fisher of every
quantised weight on a slice of the training stream. With today's per-row step and the real code entropies as the
baseline rate, compute the rate of the optimal per-weight allocation at equal Σ h_i·D_i. Kill line: estimated saving
< 0.06 bits/weight (≈ 0.15 MB of S) including space-filling, or the within-row AM/GM of h too small.
If it survives: a ladder-rung variational QAT run (≤ 5 GPU-h) at equal coded bytes vs int4 QAT.

**Untried families (my list, ceilings in S):**
1. this family (0.25–2.5 MB);
2. S accounting: re-read the rule's same-program clause ("paid twice"), inventory the ~298 KB non-weight bytes per
   program (≤ 0.3 MB unless the rule reads otherwise);
3. coder-value weighting of the in-sample loss (repeats the CM gets anyway) — probably slot 09's;
4. epoch scaling of the in-sample loss (is ~700 epochs converged?) — probably main line 04;
5. hours bundle sold to zero-byte buyers (0.1–0.25 MB);
6. antithetic twin network on the same int4 codes (< 0.3 MB);
7. canonical (case/entity/whitespace-normalised) transformer view + CM residual (0.1–0.3 MB);
8. metadata into the transformer (≈ 0.3 MB, likely 09/53);
9. price of an hour via a faster transformer kernel (contingent on buyers, ≤ 0.5 MB).

## 2026-11-25T17:00Z — first pick killed by reading; second family claimed
Per-weight precision died on slot 48/46 measurements (K-FAC diagonal no guide: ×4.7 vs ×1.9; flips wrong sign; REC
overhead > ideal gain; int4-bandwidth kernel; 10–13 % QAT retention). See board/log.md 17:00Z.

**Second family (claimed): QAT retention r of a capacity change.** Questions the r = 1 that closed the size axis
(slot 28) and that slot 64's reallocated widths will also need. Measured on slot 33's ladder with slot 48's QAT
harness: matched {ctl, ×0.5-MLP} pairs, prune mode at k10/k20/k40 and from scratch at k40, QAT 12 epochs at the
p2l2x20 price per stored bit; r = ΔCE_int4 / ΔCE_bf16. Kill line in board/log.md 17:05Z (dead if r ≥ 0.75 with no
fall in ln N; survives if extrapolated r ≤ 0.60). Not assumed: that QAT cannot change a capacity gap because it adds
no parameters; that smaller models are less quantisation-robust (LLM lore, held-out regime).
Branch exp/66-r-qat (worktree $HP_WORK/wt/66), runs $HP_WORK/runs/66-rqat/.

## 2026-11-25T20:40Z — second family killed by measurement; slot closed
r (QAT retention of a ×0.5 MLP width gap): prune k40 0.810, k20 0.855 (rises with N, ln-N fit 1.07 at full size),
from scratch k40 0.972. Kill line met; slot 28's r = 1 stands. Write-up docs/notes/66-r-qat.md. GPU 2.48 GPU-h.
