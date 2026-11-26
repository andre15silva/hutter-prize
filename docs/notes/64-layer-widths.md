# Slot 64 — per-layer MLP widths at fixed bytes (fresh explorer)

_2026-11-25. Code: branch `exp/64-layer-widths` (worktree `$HP_WORK/wt/64`, from `exp/38-depth-prune`),
`harness/slot64/`. Runs: `$HP_WORK/runs/64-widths/` (`eval0/` screen A, `full/pg768/` test B)._

## Question
Slot 28 found today's MLP width (d_mlp 1024) to be the S-optimum, with a steep minimum. But d_mlp is one config value:
every one of the 16 MLPs has 1024 units, and all of 28's arms (p512, p768, w1536) scaled every layer by the same
factor. The S-optimal *allocation* of the same 16,384 units over the 16 layers was never measured. A reallocation keeps
the container bytes (per-unit cost is nearly the same in every layer) and the run time (same MACs) and changes only
the bits.

## Arithmetic
Per layer, log-linear: CE = c − Σ b_l ln N_l. At fixed Σ N_l the optimum is N_l ∝ b_l and the gain over uniform is
B · KL(w ‖ uniform), w = b / B, B = Σ b_l = the uniform-width slope (slot 28's prune arms: 0.14–0.20 bits/token per
e-fold after retraining). The log-linear form is the least curved one, so this is an upper bound for a given w.
1 bit/token = 46.6 MB of S (s = 0.765).

## Screen A: eval0 per-layer marginal damage (PASSED)
Job 18481566, 1 A100, 12 min. warm_bf16 (the init of the recovery control and of slot 28's p768), k40 package
(12.46 M tokens), bf16. A removed unit = its down-projection column set to zero (exact deletion). Units chosen by slot
28's full-package Fisher saliency, p768's rule (checked: `uni:256` is exactly p768's removed set).

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| −128 units, Δbits ×1e3 | 16.6 | 13.0 | 7.8 | 11.4 | 7.4 | 9.0 | 4.5 | 7.0 | 10.9 | 9.5 | 9.3 | 6.6 | 10.5 | 7.9 | 5.4 | 5.8 |
| −256 units, Δbits ×1e3 | 41.9 | 31.8 | 18.5 | 27.4 | 17.3 | 20.4 | 10.8 | 16.2 | 24.9 | 21.1 | 21.1 | 13.8 | 22.6 | 16.4 | 11.2 | 12.1 |

* Spread of the per-layer slope 3.7× (128) / 3.9× (256). Damages are near-additive (uni:256 = 0.95 × the sum of the 16
  single-layer removals).
* KL(w ‖ uniform) = 0.054 / 0.069 nats ⇒ bound 0.43 / 0.55 MB at B = 0.17 (0.35–0.65 MB over B 0.14–0.20). With
  the engine's d_mlp cap of 1248 the capped optimum keeps 0.37 MB (B = 0.17).
* Prune-only analogue: removing p768's 4,096 units with the saliency allocation costs eval0 +0.2420 vs +0.3103 for
  the uniform set (0.78×). The pre-registered kill (KL < 0.0379 or ratio ≥ 0.95) did not fire.
* The Fisher saliency alone (no job) already gave a 2.9× spread and KL 0.043.

## Test B: does the layer difference survive retraining? KILLED
Arm `pg768`: p768's unit count (12,288) with the eval0 log-linear prune-only allocation of w256 (cap 1024):
widths 1024,1024,754,1024,703,831,437,659,1018,857,859,563,919,668,454,494. Recipe = the recovery control's cfg from
warm_bf16 (4 A100, lr 5e-4, same seed and loader order), only init (`resize64.py`) and the per-layer MLP shapes
(`rx7q_widths64.py`) changed; stop at e4; gate33 `damaged` + watcher sidecars. Job 18481569, 47 min (≈ 3.1 GPU-h).
Evidence: `$HP_WORK/runs/64-widths/full/pg768/{train/result.json,jobs/18481569/}`.

| | e4 eval (bits/token) | dCE vs control 1.4063027 | vs p768 |
|---|---:|---:|---:|
| p768 (slot 28, uniform 768) | 1.4449375 | +0.03863 | 1 |
| **pg768 (this slot)** | **1.4442630** | **+0.03796** | **0.983** |
| prediction if eval0 differences survived | | +0.031 | 0.81 |

* Pre-registered kill line (> +0.0363) fires.
* Train-loss gap to p768 by epoch: −0.0164, −0.0028, −0.0022, then ≈ −0.0007 at the e4 eval. The advantage the eval0
  map promised is healed away in about two epochs, and what is left is still shrinking.
* Fit: with w_post ∝ w_eval0^γ, ratio 0.983 gives γ ≈ 0.45 (γ = 1: 0.81; γ = 0: 1.13, because a skewed allocation of
  equal-value layers loses by Jensen). Reallocation bound at γ 0.45: ≈ 0.11 MB (B = 0.17); capped r1248 arm ≈ 0.05 MB;
  both before the further shrink the epoch trend implies. Below the 0.3 MB bar. Family closed; the r1248 arm is not
  requested.
* Lesson: eval0 per-unit damage (and Fisher saliency) overstates *between-layer* differences in the value of MLP width;
  retraining equalises them within a couple of epochs. Slot 28's uniform-width optimum also holds per layer to within
  ≈ 0.1 MB.

## Not verified
* QAT retention of a reallocation. Slot 46's per-tensor *precision* reallocation kept only 10–13 % of its gain, but
  a capacity change is different. Slot 66 (docs/notes/66-r-qat.md) measured the QAT retention of a halved-MLP gap at
  r = 0.81 / 0.855 (k40 / k20, pruned) and 0.972 (k40 from scratch), rising to ≈ 1 at full size. Its r < 1 in prune
  mode is healing during QAT, not quantisation. So test B is judged on its e4 float gap as registered (no QAT bonus
  expected), and the r1248 projection is budgeted at r ≈ 1.
* Engine/export support for per-layer d_mlp (slot 28: msd divisor and `config.ints[5]`; > 1248 needs a loop change).

## What I would try next
Nothing in this family: the cheapest remaining variant (mixer vs MLP split, per-layer KDA heads) rests on the same
eval0 heterogeneity that retraining just erased, and slot 38 found every whole unit ≥ 16.6× break-even. From my list,
every other family died on paper (see board/slots/64-layer-widths.md). One reusable result: `resize64.py` +
`rx7q_widths64.py` train arbitrary per-layer MLP widths (prune and widen) with the stock recipe.
