# Slot 73 (fresh explorer): annealed soft rounding inside QAT (killed); Quant-Noise as a small recipe add-on

_2026-11-26. Branch `exp/73-annealed-qat` (worktree `$HP_WORK/wt/73`, from exp/68-train-frontier@0423953), code
`harness/slot73/`. Runs `$HP_WORK/runs/73-pqn/{k40,k20}` (`r73.json` per rung), logs `runs/73-pqn/logs`. GPU 2.53 A100-h
(jobs 18483871, 18484225; account 2026-259). CPU ≈ 0. Pre-registrations and verdicts: board/log.md, slot 73 entries of
2026-11-26._

## What and why
The lead's target was the int4 rounding loss (≈ 0.069 bits/token ≈ 3.2 MB). The training set is the test set, so
QAT's objective (in-sample CE + λ·weight bytes) already is the true objective. At a fixed grid and container, the
only lever left is to find a better point of that same objective. Grid, codebook, lattice, precision and coding
changes all lost after retraining (23, 35, 46, 48, 51, 60, 65, 66). Slot 72 changes the bf16 parent and slot 40
patches the end of QAT. This slot changes the QAT forward pass itself, during its first 60 % of updates:
* each step, a share 1 − p of the rows of every per-row int4 weight quantizer is not hard-rounded;
* p ramps linearly from P0 to 1 at f = 0.6;
* then plain STE QAT runs to the end, so the shipped codes are co-adapted.

Two soft forms: **Quant-Noise** (Fan et al. 2020: soft rows in float, exact gradients) and **pseudo-quantisation noise**
(DiffQ/NIPQ: w + s·U(−½, ½), s detached). Nothing at ship time changes: same container format, kernel and size term.

## How
* `rx7r_pqn.py` wraps upstream's `fakequant.install`. PQN73_MODE=none means no wrapping, i.e. slot 68's exact code path.
* The update fraction is taken from `Optimizers.update_learning_rate_schedule`.
* The masks and the noise are seeded by (update fraction, tensor index).
* The recipe is slot 68's ladder QAT (c1 size term, 12 epochs, lr 5e-4 cosine) on slot 33's cooled from-scratch parents
  ctl.c128 (160 epochs) at k40 and k20.
* Each model is baked, then evaluated strict in-sample on every scored token. Bytes = KT code length + 7.06 bits per row.
* Rung S-proxy = 0.765·ΔCE·T/8 + 2·Δbytes.
* Kill line: ΔCE ≤ −10 % of the rung's QAT gap, with S-proxy ≤ ctl, on both rungs.

## Numbers
| rung | arm | int4 bits/tok | ΔCE vs ctl | share of gap | bytes | Δbytes | S-proxy |
|---|---|---:|---:|---:|---:|---:|---:|
| k40 (gap 0.03353) | ctl | 1.942372 | – | – | 126,795 | – | – |
| | qn50 (Quant-Noise, P0 0.5) | 1.941558 | −0.000814 | 2.4 % | 126,503 | −292 | −1,553 |
| | **qn0** (Quant-Noise, P0 0) | 1.941287 | −0.001085 | 3.2 % | 126,199 | −596 (−0.47 %) | −2,485 |
| | pqn0 (PQN, P0 0) | 1.942458 | +0.000086 | −0.3 % | 126,729 | −66 | −29 |
| k20 (gap 0.03778) | ctl | 1.848039 | – | – | 229,691 | – | – |
| | **qn0** | 1.847569 | −0.000470 | 1.2 % | 228,590 | −1,101 (−0.48 %) | −3,309 |

Run-to-run noise (my ctl against slot 68's identical arm) is 0.00043 bits/token and 52 B at k40, and 0.00001 at k20.

## Reading
* **Killed.** No arm reaches 10 % of the gap. The best keeps 3.2 % at k40 and 1.2 % at k20; it shrinks with size
  and is within 1–2.5× noise.
* PQN noise does nothing. Float rows help a little, and the larger the early float share, the more they help.
  Literature 41's "≈ 0 at 4 bits for estimators beyond STE" holds here, and so does its 0–0.15 MB for idea 4.
* The one consistent effect is bytes: −0.47 % / −0.48 % of the container on both rungs, at equal or better CE.
  The size term finds a slightly sparser code distribution when the early QAT is partly in float.
* Full-size conversion:
  * bytes: −33 KB;
  * CE as a share of the 0.069 gap: −39 … −103 KB (weak);
  * total ≈ **−35 … −136 KB, central ≈ −70 KB** (attempts row `73-qat-quantnoise`).
* It costs nothing at ship time. Whether it stacks with slot 40's end-of-QAT finish is not measured.

## Other families on my list (all below the bar or dead before measuring)
* G2, epochs inside QAT instead of the bf16 parent: slot 04 found 20 vs 40 QAT epochs gave no gain at matched bytes.
* G3, LQER-style low-rank higher-precision residual trained in QAT: needs ≈ 0.042 bits/token per MB of container,
  about 2× the efficiency of adding a bit to every weight (±15 grid). Int4 noise is full-rank, and slot 46's retention
  is 10–13 %.
* G4, document-addressed memory (per-article latents): slot 17 (paid once) ≈ 0. Jointly trained and paid twice is
  < 0.3 MB.
* R1, weight-view self-ensemble (dropout/dither masks on the last 2 of 16 layers, ≈ 3.3 h):
  * it sits in the ≤ 40 KB/CPU-h buyer class (53/56/25), so ≤ 0.13 MB;
  * dropout costs in-sample fit, and slot 53's input-view ensemble gave −0.039 %.
* P1, a dictionary taking over the strings where int4 loses most: slot 45 found the gap spread over all content
  classes and tensor groups, and slot 70 bounds dictionary growth at ≤ 98–234 KB.
* P2, a network-only view of numbers/dates: covered by 10/27.

## What it would take to ship / next
One full-scale QAT arm uses p2l2x20's recipe (20 epochs from parent2, λ ×2), with `harness/slot73/rx7r_pqn.py` as the
trainer and PQN73_MODE=qn, P0=0, F1=0.6. It costs about as much as p2l2x20 (2 A100 × ~10–14 h). It is worth running only
inside a main-line QAT run that happens anyway, for example together with slot 40's finish. Expected −35 … −136 KB.
For the int4 gap itself, this result and slots 04/40/68 together point to the same conclusion: STE QAT with the size
term already sits close to the best int4 point reachable by changing the optimiser path.
