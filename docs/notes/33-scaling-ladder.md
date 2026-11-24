# Slot 33 — a calibrated scaling ladder for transformer design changes

_2026-11-24. Code: branch `exp/33-scaling-ladder` (worktree `$HP_WORK/wt/33`), `harness/slot33/`. Runs and tables:
`$HP_WORK/runs/33-ladder/` (`results.tsv` = every evaluation, `calibration.json` and `fit33.out` = the fit, `lr.json`
= the LR sweep). Rung packages: `$HP_WORK/pkg/s33-k{10,20,40}`. GPU ≈ 56 GPU-h (cap 60, user exception). CPU < 1 core-h
outside the GPU jobs._

## Answer
* **The pre-registered calibration PASSES.** All five signs are right, and four of five predictions are within a factor
  of 2 of the full-scale result. The margin is thin: the window target is 2.2× too large, the bands are wide (±0.007 to
  ±0.029), and the secondary (epoch-4/8) points are poor.
* **The same ladder run at the full model's own learning rate passes cleanly.** It is the lr 5e-4 diagnostic, added
  after seeing the first rung, so it is not pre-registered:
  * primary ratios 1.06 / 0.71 / 0.79 / 1.28 / 1.10;
  * all four secondary points within ×2;
  * noise about 5× smaller.

  This is the recommended setting.
* **It works only after extrapolation.** The largest rung alone (1/10 scale) under-predicts every capacity-type gap by
  1.5–4×: gaps grow with model size. The window gap is zero at the two small rungs and appears only at k10.
* **What is calibrated is the mode-matched ladder:** fine-tune or prune of a trained parent, and the tie's damaged
  restart. From-scratch gaps at the rungs differ from the fine-tune gaps of the same change by up to 2–3× (same sign).
  For a from-scratch redesign (a tokenizer), the ladder therefore predicts the sign and the order of magnitude. A
  factor-2 magnitude claim is unverified, because no full-scale from-scratch truth exists.

## 1. Ladder
* **Rungs = document samples of the real package.** k = 10 / 20 / 40 take every k-th document of the full training
  package with its real dump rows and full-stream PPMd priors (`slice33.py`; 98 documents per rung checked
  bit-identical to the source loader in every field). The rungs nest.

  Documents, not a contiguous slice, for two reasons. The stream is in readalike order and starts with a 15.3 M-token
  preamble (62 % of the C40 prefix). And the transformer never attends across documents.

  Scored tokens: 49.61 M / 24.65 M / 12.46 M (1/9.82, 1/19.8, 1/39.1 of 487.3 M).
* **Model:** upstream rx7q.py with the leader's block unchanged (16 layers, KDA×3 + windowed attention, AttnRes,
  value embeddings, prior embedding and mixing, predecessors, match channel). Only the width shrinks: d = 60 / 42 / 30,
  3 heads of d/3, d_mlp = 16d/3. That gives 966 k / 494 k / 267 k parameters, i.e. 0.0195 / 0.0200 / 0.0215 per token
  (full 0.0191).
* **Batch:** one micro-batch of 2^17 positions per step (the loader's minimum).
* **LR rule (pre-registered):** best final loss of 16-epoch cosine sweeps over {5e-4, 1e-3, 2e-3, 4e-3}.
  * k10: 2.0998 / 1.9977 / 1.8985 / **1.8393**;
  * k40: 2.3622 / 2.2932 / 2.2283 / **2.1688**;
  * so **4e-3** everywhere, the top of the grid.
* **Parent per rung:** constant-LR trunk of 128 epochs, cooled over 32 epochs. In-sample bits/token: k40 1.9084, k20
  1.8103, k10 1.7122. Not converged: cooled L(E) at E = 16/32/64/128 still falls 0.02–0.04 per doubling (table §4).
* **Fine-tune arms (recovery plan):** 60-epoch b1 plan (re-warm 0.1 → 1 over 2 %, cosine to 0.025), stopped after
  e16. Arms: ctl, ctl2 (noise), w15 / w15b (widen seeds 5/6, function-preserving: eval0 = parent exactly), p075 / p05
  (Fisher prune; eval0 +0.19…+0.26 / +0.62…+0.85), win1024.
* **Tie arms:** slot 08's aligned average on T2 (eval0 4.69 / 6.30 / 6.98 bits; full 7.885). Then t2 and u2 run a
  28-epoch b1 plan.

## 2. Calibration (bits/token, arm − matched control; prediction = least-squares line in ln N through the 3 rungs, read at N = 9,285,596)

**Pre-registered (rung LR 4e-3): PASS.**

| target | full | k40 | k20 | k10 | prediction ± 2 SE | ratio |
|---|---:|---:|---:|---:|---:|---:|
| C1 w1536 e16 | −0.0205 | −0.0065 | −0.0055 | −0.0095 | −0.0142 ± 0.0129 | 0.69 |
| C2 p768 e4 | +0.0386 | +0.0068 | +0.0142 | +0.0170 | +0.0357 ± 0.0134 | 0.93 |
| C3 p512 e16 | +0.0712 | +0.0198 | +0.0247 | +0.0291 | +0.0456 ± 0.0073 | 0.64 |
| C4 win1024 e16 | +0.0080 | −0.0065 | −0.0013 | +0.0022 | +0.0176 ± 0.0082 | **2.21** |
| C5 T2 tie e28 | +0.0827 | +0.0491 | +0.0512 | +0.0648 | +0.0912 ± 0.0288 | 1.10 |
| secondary: C1 e4 / C3 e4 / C4 e4 / C5 e8 | −0.0054 / +0.082 / +0.0069 / +0.0697 | | | | −0.0216 / +0.030 / **−0.0088** / +0.054 | 4.0 / 0.37 / sign wrong / 0.78 |

Noise at lr 4e-3: ctl2 − ctl = ±0.002 at every rung, and w15 vs w15b differ by up to 0.008 at e4. Re-warming a
converged parent to 4e-3 lifts the control by +0.07 to +0.10 at e4 (k40 1.9084 → 1.9798; k10 1.7122 → 1.8079) and
washes out much of the parent. At full scale the recovery control is flat. This is why the early points fail.

**Diagnostic (same inits, the full model's lr 5e-4; decided after seeing k40 at 4e-3, not pre-registered).** The
control stays flat, as at full scale: k10 1.7122 → 1.7221 (e4) → 1.7193 (e16). ctl2 − ctl ≤ 0.0001.

| target | full | k40 | k20 | k10 | prediction ± 2 SE | ratio |
|---|---:|---:|---:|---:|---:|---:|
| C1 w1536 e16 | −0.0205 | −0.0016 | −0.0046 | −0.0089 | −0.0217 ± 0.0025 | 1.06 |
| C2 p768 e4 | +0.0386 | +0.0274 | +0.0268 | +0.0275 | +0.0274 ± 0.0036 | 0.71 |
| C3 p512 e16 | +0.0712 | +0.0468 | +0.0471 | +0.0502 | +0.0560 ± 0.0072 | 0.79 |
| C4 win1024 e16 | +0.0080 | −0.0009 | +0.0001 | +0.0032 | +0.0103 ± 0.0051 | 1.28 |
| C5 T2 tie e28 | +0.0827 | +0.0438 | +0.0452 | +0.0616 | +0.0911 ± 0.0376 | 1.10 |
| secondary: C1 e4 / C3 e4 / C4 e4 / C5 e8 | −0.0054 / +0.082 / +0.0069 / +0.0697 | | | | −0.0035 / +0.052 / +0.0125 / +0.0696 | 0.65 / 0.63 / 1.8 / 1.00 |

**Readings.**
1. **Extrapolation is essential.** k10 alone gives 0.43 / 0.71 / 0.70 / 0.40 / 0.74 of the truth (lr 5e-4). Gaps grow
   with N, close to linearly in ln N for widen, window and tie.
2. **Prune gaps are nearly flat in N**, so their extrapolation under-shoots by 20–30 %. Because the fit is linear in
   ln N, a curved trend would be missed.
3. **The window gap is a capacity effect.** Small models do not use 2,048 tokens of context: the gap is 0 at k40/k20
   and appears only at k10. The ladder sees it only as a trend, with a large relative error. **The smallest rung must
   be large enough for the effect to exist at all.**
4. **Wide bands come from the lever.** The 1.3-unit span in ln N is extrapolated over 2.3 units (SE ≈ 3.3× the
   per-rung noise). Halving the noise, or adding a 1/5 rung, is the cheapest way to tighten them.

## 3. From scratch (what a tokenizer screen would actually run)
Cooled WSD losses exist only for some designs (budget). k40: ctl and w15 at E = 16…128, p05 at 16…64. k20: ctl,
plus w15 at 16…64. Uncooled constant-LR trunk evals at E = 128 for all.

| design | k40 | k20 | k10 | ln-N extrapolation | full-scale fine-tune analogue |
|---|---:|---:|---:|---:|---:|
| w15 (d_mlp ×1.5), trunk E=128 | −0.0107 | −0.0095 | −0.0177 | −0.029 | −0.0205 (e16) |
| w15 cooled E=64 | −0.0152 | −0.0186 | – | | |
| p05 (d_mlp ×0.5), trunk E=128 | +0.0191 | +0.0174 | – | +0.009 | +0.0712 (e16 prune) |
| t2 (tied l ↔ l+8), trunk E=128 | +0.0499 | +0.0488 | – | +0.044 | +0.0827 (damaged restart) |
| win1024, trunk E=128 | −0.0048 | – | – | | +0.0080 |
| ctl2 − ctl (noise), trunk E=96 | +0.0071 | | | | |

The tie, the one target whose full-scale mode is near from-scratch, agrees between modes at the rungs: from-scratch
+0.050 / +0.049 against damaged-restart +0.044…+0.065. Width does not agree:
* a from-scratch half-width model loses much less than a pruned one (+0.019 vs +0.047);
* a from-scratch wide model gains more than a widened one (−0.011…−0.018 vs −0.002…−0.009).

Constant-LR trunk comparisons carry ≈ 0.007 of seed noise, so a from-scratch screen must compare cooled losses, with
2 seeds. The L∞ fits (L = L∞ + A·E^−α on 3–4 cooled points) are unstable: k40 w15 gives L∞ gap −0.041, k20 gives
−0.017. Compare at a fixed, cooled E rather than through L∞.

## 4. Cost of screening one design, and recommended settings
* **Measured cost.** A rung step costs ≈ 0.4× a full-model step per position whatever the width. fla's KDA kernels pad
  20-wide heads to 64 (profile: KDA 40 %, AttnRes 20 %, matmuls 19 %), and arms sharing a GPU gain nothing.

  Per epoch: k10 ≈ 110–130 s, k20 ≈ 60–65 s, k40 ≈ 30 s on one A100.
* **Fine-tune-mode screen** (parents exist): 16 epochs at three rungs ≈ 0.6 + 0.3 + 0.15 ≈ **1.0 GPU-h per design**
  (one seed suffices at lr 5e-4: noise 1e-4).
* **From-scratch screen** (tokenizer: new rung packages plus a new control): 128-epoch trunk plus 16- and 32-epoch
  cooldowns (E = 64, 128) = 176 epochs ≈ 5.4 (k10) + 3.0 (k20) + 1.5 (k40) ≈ **10 GPU-h per design per seed**. The
  control is shared across designs. Two seeds for one design plus its control ≈ **40 GPU-h**; at k20/k40 only it is
  ≈ 18 GPU-h, but then the extrapolation lever doubles. Plus about 1 h of CPU per rung package (build and slice), and
  about 3 h for a full package rebuild under a new preprocessor.
* **Recommended settings:**
  * fine-tune at the full model's LR (5e-4), not a swept rung LR;
  * three rungs at k = 10/20/40, extrapolated linearly in ln N (never read the top rung alone);
  * report the ±2 SE band;
  * add a k = 5 rung (2 M parameters, ≈ 0.25 GPU-h per epoch) when the effect depends on capacity (context, vocabulary);
  * from scratch, compare cooled losses at fixed E with 2 seeds;
  * width-adapted KDA heads (dh 64 at fewer heads) would cut the cost about 3×, but they change the block.

## 5. What the ladder cannot see (to be priced by the lead)
* **QAT retention.** Everything here is bf16. A training-state gain kept ≈ 20 % after QAT (slot 04); capacity changes
  are assumed to keep r ≈ 1 (slot 28, unmeasured).
* **The 0.765 pass-through:** ΔS ≈ 0.765 × ΔCE × 487.3 M / 8, so 0.01 bits/token ≈ 0.47 MB.
* **Container bytes,** counted twice at the post-QAT bits/weight.
* **CPU inference time** (85 KB/h on the chart). The engine and NP2 export at a new shape.
* **Convergence.** The rung parents (160 epochs) are less trained than the leader (~700 epochs + QAT), and they are
  still improving. Gaps that shrink with training (slot 32) will be over-predicted.
* **Tokenizer-specific:**
  * normalisation per byte of enwik9: tokens here are coder-stream bytes, and the per-document byte count is needed;
    the global ratio is 0.488 tokens/byte;
  * a new PPMd prior on the new stream;
  * inserted rows and the match channel;
  * pairing documents across two tokenizations (page index in `seiten.tsv`).

## 6. Operational record
Jobs: 18437220 (throughput), 18437234 (sweep, OOM at 4 arms/GPU), 18437342/44, 18437356 (profile), 18437758–60,
18438286, 18438489 (diagnostic), 18438776/77, 18439162, 18439567/68, 18440201, 18440877. Cancelled within minutes
(stale bindings): 18437235/36/43/45, 18437357, 18437743.

Fixed runner bugs:
* a bare `wait` hung a job on an empty step: 18437760, 1 GPU-h lost;
* an orphaned watchdog touched STOP on two k10 trunks: k10 w15 stopped at e11 and resumed;
* rx7q restarts result.json on resume: collect33 reads the EVAL lines of every job log.

Details in board/log.md (2026-11-23 14:20Z – 2026-11-24).
