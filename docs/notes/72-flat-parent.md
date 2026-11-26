# Slot 72 (fresh explorer): a flat parent, so that int4 keeps the memorised detail

Branch `exp/72-flat-parent` (worktree `$HP_WORK/wt/72`, code `harness/slot72/`: `rx7q_sam72.py` = upstream rx7q.py plus an
optional sharpness-aware step; `job72.sh` runs the arms; `qat72.sh` = slot 68's arm68.sh with paths; `r72.py` analysis).
Runs `$HP_WORK/runs/72-flat/k40/`, results `runs/72-flat/r72.json`. GPU 2.3 A100-h (jobs 18483124 cancelled after
11 min, 18484066, 18484067; account 2026-259). CPU ≈ 0.

## What and why
The lead's target for this slot was the int4 rounding loss: ≈ 0.069 bits/token (≈ 3.2 MB of S) between the bf16 parent and
the shipped int4 model. Slot 68 measured that this gap grows with bf16 training length. Every change to the quantiser had
already lost after retraining. This slot left the quantiser, size term, QAT recipe, container and coder unchanged. It changed
only **where the bf16 parent's detail sits**: the last bf16 epochs (the cooldown) took the gradient at a worst-case
perturbation shaped like int4 rounding (SAM). The hypothesis was that memorised detail would then lie in directions the int4
grid keeps.

The literature review (41, training.md §4) lists only SAM *inside* QAT (SAQ, main line, not started). It rejected flatness
*of the parent* on the premise that the QAT endpoint ignores parent quality, and slot 68 had measured that premise false. So
this was untested.

## How
* **Perturbation.** Only the 155 int4-quantised tensors are perturbed. The perturbation is the worst case inside the
  ellipsoid Σ (e_ij / D_i)² ≤ ρ², where D_i = max|w_i·|/7 (one int4 grid step of row i) and ρ = c·√(N/12), with
  N = 260,544 weights. At c = 1 this is the norm of int4 rounding noise in grid units. The step is e = ρ D² g / ‖D g‖, the
  gradient is taken at w + e, and the update is applied from w.
* **Rung.** k40 (slot 33). Every arm starts from slot 33's ctl trunk at epoch e0064 and is cooled with ctl.c64's exact cfg
  (16 epochs, 4e-3 → 0.025×, one micro-batch per step). It then gets slot 68's ladder QAT (c1 size term, λ 2.11e-7,
  12 epochs), a bake, and a strict in-sample evaluation (12,458,841 tokens).
* **Controls.** ctl and ctl2 are identical configurations, so their difference is the run-to-run noise.
* **Kill line.** Pre-registered in board/log.md at 2026-11-25T21:25Z, with the c values moved down at 01:25Z before any int4
  result: the family is dead unless some arm beats ctl's int4 by ≥ 0.0023 bits/token (10 % of the rung's QAT gap) at an
  S-proxy no worse than ctl's.

## Numbers (k40, bits/token in-sample; dS_rung = 0.765·Δint4·T/8 + 2·Δbytes)
| arm | c | perturbed − clean loss (nats, start → end) | bf16 | int4 | QAT gap | gap / ctl | bytes | Δint4 vs ctl | dS_rung |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| ctl | 0 | – | 1.94741 | 1.97088 | +0.02347 | 1 | 126,437 | – | – |
| ctl2 | 0 | – | 1.94714 | 1.97097 | +0.02383 | 1.015 | 126,488 | +0.00009 | +206 B |
| r001 | 0.01 | +0.016 → +0.007 | 1.95640 | 1.97389 | +0.01749 | 0.745 | 126,125 | **+0.00301** | +2,965 B |
| r003 | 0.03 | +0.067 → +0.021 | 1.97043 | 1.98030 | +0.00987 | 0.420 | 125,677 | +0.00942 | +9,703 B |
| r01 | 0.1 | +0.34 → +0.065 | 2.01211 | 2.00221 | −0.00991 | −0.42 | 124,489 | +0.03133 | +33,427 B |

* **Noise.** ctl reproduces slot 66/68's k40 c64 arm (int4 1.97056) to within +0.0003, and ctl2 matches ctl to within 0.0001.
* **The aborted job.** Job 18483124 ran with the wrong batch (8 micro-batches per step) and c = 0.3 / 1.0. Its partial
  arms are in `runs/72-flat/aborted-18483124/` and are not used.

## Reading
* **SAM does shrink the int4 rounding loss, strongly**: the QAT gap falls to 0.75×, then 0.42×, then below zero. But it does
  so by stopping the parent from learning the detail, not by storing it more robustly. Each arm loses 3× more in bf16 than
  it gains back in the gap. Δint4 / Δbf16 = 0.33 / 0.41 / 0.48, so no c gives a net gain.
* **The cost is linear in c down to the smallest arm** (≈ +0.30 bits/token per unit c, both in int4 and in dS_rung), so the
  curve has no interior optimum. A smaller c only tends to zero effect. The container shrinks a little (−312 B at c = 0.01,
  −0.25 %), which is far too little to pay for the loss.
* **What this says about the target.** Along the sharpness direction, the detail int4 loses is exactly the detail that makes
  the bf16 minimum sharp, and removing it is a loss. This supports reading the bf16-int4 gap as a rate necessity of the
  container (≈ 3.6 bits/weight here). The alternative reading, a fixable property of the point the trainer ends in, fails
  this test.
* **Full-scale conversion** (weak, for the chart only). Taking r001's Δint4 at the full rate without capacity scaling:
  +0.0030 × 46.6 MB/0.01 ≈ +140 KB, less −0.25 % of 2 × 3.74 MB ≈ −19 KB, so **≈ −120 KB of S** (sign certain).
  Capacity-type gaps grow with size on the ladder, so the true value is likely worse.

## Other families on my list (ceilings and status)
* **Channel-simulation / relative-entropy coding of a Gaussian weight posterior (MIRACLE).** Dead by arithmetic. The
  per-block overhead of ≈ log2(KL+1)+1 bits at encodable block sizes (KL ≤ 20–24 bits) exceeds the 0.254 bit/weight
  space-filling gain. Fixed-C MIRACLE is a random-codebook VQ at block length ≈ 7 and is dominated by lattices (slot 23).
  Slot 35 §2 reaches the same overhead verdict.
* **Gauge choice against rounding (AWQ/SpinQuant-style absorbed transforms).** Slot 35 counts only V/O GL(64) on the 4
  softmax layers and the residual O(192) as remaining exact symmetries. The rotation Gaussianises the weights (+0.10 b/w at
  equal MSE, lit review 39). Expected ≈ 0; not run.
* **INQ (incremental freeze quantisation).** Superseded by QAT in the literature, and this slot's result suggests the loss
  is a rate trade rather than an optimiser-path effect. Low prior; not run.
* **Shipped tables for memorised detail.** Every shipped bit costs 2×, so ≈ 0 by arithmetic.
* **Run-time direction:** document-routed experts at equal container bytes, freeing ≈ half the transformer hours. Needs a
  buyer for the freed hours (none measured above ≈ 40 KB/h) and specialisation that beats dense at equal total parameters.
  Not run.
* **Preprocessing-split direction:** morphological factorisation of dictionary codes (stem + inflection rows). Slots 34/55
  found unit changes lose; ≤ 0.2 MB on paper. Not run.

## What would reopen it
A parent change that lowers the bf16-int4 gap while keeping the bf16 loss (Δint4/Δbf16 < 0 at Δbf16 ≈ 0). SAM is not that.
Its trade ratio (0.33–0.48 of the bf16 cost passed to int4) is a cheap yardstick for any other "robust parent" idea:
weight-noise injection, larger LR, or short anneals. Each can be screened with this rung and this script for ≈ 1 GPU-h.
