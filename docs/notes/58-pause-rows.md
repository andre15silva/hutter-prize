# Slot 58 (fresh explorer): uncoded pause rows as compute at fixed weight bytes — negative

_2026-11-25. Code: branch `exp/58-pause-rows` (worktree `$HP_WORK/wt/58`), `harness/explore58/` (`pause_proxy.py`,
`pause_proxy.sbatch`, `rowcost.sbatch`). Evidence: `$HP_WORK/runs/58/`. GPU ≈ 1.2 GPU-h (jobs 18479682–85, 18480446),
CPU ≈ 1.2 core-h (job 18479709)._

## Question
Weight bytes bind and run time has some slack. Can rows that carry no information buy bits? A causal rule inserts a
"pause" row (a new input token, not coded) after the rows before the costliest predictions. The first rule put one
after every space byte: 106.66 M rows (+21.9 %). The word starts that follow a space cost 2.58 bits/row, about 32 % of all bits.
A pause row is not coded, so only the transformer pays for it. Not assumed: that slot 25's looped-depth result
transfers to extra sequence positions; that the current rows per byte are right when bytes, not time, bind.

## Method
* Proxy: slot 52's `prior_proxy.py` (slot 34 arm B: RoPE, RMSNorm, ReLU² MLP, real per-row PPMd prior embedded and mixed
  into the head), on the real coder stream of `pkg/neif2-full` from row 20 M. In-sample total bits over exactly the
  same n real targets in every arm; the row before a pause has its target masked, and the pause row predicts the real
  token with the same prior.
* S1: d128 L4 (0.87 M params), 20 M rows, 16 epochs, seeds 1 and 2. S2: d256 L6 m1024, 40 M rows, 8 epochs, lr 1e-3.
* Controls: orig (equal text epochs) and **orig-eq** (orig with the pause arm's step count, the pre-registered control,
  because offline training compute is free). Post hoc: the pause arm with T = 623, which gives the same text per window
  as orig at T = 512.
* Row cost at the shipped kernel: slot 08's bit-exact `bench_block` (shipped container, real rows, 3 regions, 20k rows × 5
  repetitions, one pinned core of an EPYC 9534). The (space, pause) pair can run as a 2-row block with no speculation,
  because the pause row's input is known as soon as the space is decoded.

## Numbers (positive = pause worse)
| proxy | vs orig-eq | after-space targets | other targets | vs orig |
|---|---:|---:|---:|---:|
| S1 seed 1 / 2 | +0.95 / +1.53 % | +0.27 / +0.67 % | +1.31 / +1.99 % | +0.28 / +0.72 % |
| S2 seed 1 | **+1.76 %** | +1.26 % | +2.05 % | +0.36 % |
| S1, T = 623 (post hoc) | +1.07 / +1.65 % | +0.44 / +0.64 % | +1.40 / +2.17 % | |

Row cost: a 2-row block costs 0.825 / 0.840 / 0.856 of a single row per row, so a blocked pause row costs 0.65–0.71 of a row.
For the full rule that is 3.4–3.7 h at 175 µs/row.

## Reading
* The pause rows hurt. The targets they were meant to help also get worse, and the effect grows with model size.
* Context does not explain it. With the window widened to cover the same text, the result is just as bad.
* Training steps do not explain it either. The pause arm gets the same extra steps that are worth −0.7 to −1.4 % to orig, and it
  still ends behind orig without those steps.
* The likely cause is that the rows dilute what the model sees: positions, attention and the share of real targets per
  step. The extra parallel computation does not pay for that.
* In KB of S: G ≈ 0.77 × (−1.76 %) × 85.6 MB ≈ −1.16 MB for 3.5 h, which is ≈ −330 KB/h. Net of the 85 KB/h time charge, S
  gets ≈ 1.46 MB worse. Charted as −1460 KB. Against orig at equal text epochs it is ≈ 0.53 MB worse.
* This is the fourth way of buying bits with compute at fixed bytes, after looped depth (slot 25), same-weights input views
  (53) and a doubled KDA state (56). Those three earned at most 40 KB/h; this one loses.
* A sparser or adaptive rule (pause only when the model is uncertain) cannot fix this, because the effect is negative
  per row at the very rows it targets.

## Proxy caveats
Small models (0.87 M and 4.8 M params against 9.3 M), plain softmax attention with no KDA, 8–16 epochs, in-sample. The real
model's recurrent KDA layers could in principle use an uncoded row differently. The S1 → S2 trend, however, points
away from a gain.

## What I would try next (not this slot)
Nothing in this family. The rest of my list is below the 0.3 MB bar:
* faster kernels: hours without a buyer;
* a zero-byte online second model: ≤ 0.2 MB;
* a raw-text view for the CPU models: ≤ 0.26 MB gross before its run time;
* a canonicalised stream: < 0.1 MB;
* bits-back over parses: ≈ 0;
* retrained longer reach: ≈ 0.2 MB (slot 20);
* rotated-basis QAT: slot 48's transform coding.
