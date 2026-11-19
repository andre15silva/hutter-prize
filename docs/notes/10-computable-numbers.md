# Slot 10 (fresh explorer): computable numbers, then bytes decoupled from FLOPs

Branch `exp/10-shared-layers` (worktree `$HP_WORK/wt/10`), code in `harness/explore/10/` and `harness/gpu/share10/`.
Run outputs in `$HP_WORK/runs/10-computable/`. About 32 CPU core-hours used, no GPU.

## 1. Computable numbers (claimed family): dead

**Idea.** Unit conversions and other derived numbers are a deterministic function of the text in front of them.
A reversible transform could drop their digits instead of predicting them.

**Measured** (`count_conv.py`, job 18363762, all of enwik9, my own rule set: 36 unit spellings in 7 dimensions,
`<A> <u1> (` / `or` / `/` `<B> <u2>`, B is derivable if it equals A·f rounded to B's decimals or significant digits):

| zone | exact | off by 1 ulp | not derivable |
|---|---:|---:|---:|
| non-census pages: instances / digits of B | 14,784 / 38,511 | 1,841 / 5,372 | 5,458 / 19,790 |
| census pages: instances / digits of B | 87,856 / 208,074 | 4,712 / 11,089 | 474 / 1,825 |

Even at log2(10) = 3.32 bits per digit (no better than uniform), dropping every derivable non-census digit saves at
most 18 KB of S, or 26 KB if the non-derivable ones are counted too, before code (×2). The census numbers already go
through the leader's census block (ridge regression, nearest places). The leader also feeds conversions, infobox
pairs and ages to the transformer as fed-not-coded hint blocks (`src/computed_values.h`). Below the 100 KB kill line.

## 2. Bytes decoupled from FLOPs (switched family)

**Idea.** The transformer is limited by run time (FLOPs) and by bytes (container ×2), but the trained model is
untied: every FLOP has its own shipped weight. At equal FLOPs one can ship fewer bytes by:
(C) sharing layer weights across depth in a cycle, (D) C plus per-layer LoRA deltas, (E) PRNG-generated frozen
matrices (zero bytes). The only question is whether CE rises by less than the bytes are worth.

**What I deliberately did not assume.** That a shipped parameter must be unique; that the authors' architecture
search covered sharing. Upstream's trainer has `mlp_weight_sharing_pattern` / `attention_weight_sharing_pattern`
(set to the identity everywhere) and the C++ engine's spec says "No weight sharing". No entry or slot reports a
sharing measurement.

**CPU proxy** (`share_proxy.py`, `share_analyse.py`). Byte-level pre-norm transformers: d 128, 4 heads, MLP 512
ReLU², ctx 256, AdamW, cosine schedule. Trained on enwik9[300M : +8M] and scored **in-sample**, as the real model
is (held-out also reported). Untied arms give the curve L = a + b·ln N. Each sharing arm is placed on that curve:
r = N_eff / N_shipped. Two regimes: 3 epochs on 8 MB (jobs 18363853-859) and 30 epochs on 1 MB, a memorisation
regime (jobs 18364638-642).

| arm | shipped params | in-sample bpc, 3 ep | r | in-sample bpc, 30 ep | r |
|---|---:|---:|---:|---:|---:|
| A: 8 untied (seed 0 / seed 1) | 1,673,344 | 1.8047 / 1.8127 | – | 1.2919 | – |
| A6: 6 untied | 1,279,616 | 1.8883 | – | 1.4359 | – |
| B: 4 untied | 885,888 | 2.0272 | – | 1.6236 | – |
| C: 8 layers from 4 blocks (cycle) | 886,912 | 1.9627 | 1.19 | 1.5388 | 1.18 |
| D: C + rank-8 LoRA per layer | 1,017,984 | 1.9300 | 1.14 | – | – |
| E: 8 untied, MLP-up PRNG-frozen | 1,149,056 | 1.9754 | 0.89 | – | – |

* **E is dead.** Frozen random matrices are worth less per shipped parameter than simply removing them (r < 1),
  and they still cost FLOPs.
* **D:** LoRA deltas are worth less than their bytes.
* **C:** each shipped parameter of a cycle-shared stack is worth about 1.18-1.19 untied ones, in both regimes.
  The seed spread of 0.008 bpc gives r ± ~0.025.

**Conversion to S (weak).** Halving the unique block parameters of the real model saves about 1.83 MB of
container, i.e. 3.66 MB of S. It costs β·ln(2/r)·56.65 MB, where β = −dCE/dln N is the real model's slope at
equal FLOPs, which has never been measured on the full package. Break-even is **β\* ≈ 0.123 bits/token per ln N**
(0.088 of CE).

| assumed slope β | source | estimated ΔS |
|---|---|---|
| Kaplan-like (0.076 relative) | literature | about +0.5 MB saved |
| proxy slope (0.18 relative, 3 epochs) | measured here | −3.8 MB |
| proxy slope (0.36 relative, 30 epochs) | measured here | −11.5 MB |

Slot 05's C40 pilot (p768: +0.142 bits/token for −17 % of the parameters, about 0.6 relative) also points the
steep way. **My estimate: probably negative at real scale; confidence low.**

**Real model.** The adjacent MLPs of the shipped model share almost nothing. After greedy alignment of hidden units
their mean matched cosine is 0.16-0.18, about what random vectors give (`mlp_share_init.py`). A sharing arm
therefore has to retrain the shared MLPs; it cannot inherit them.

## 3. What it would take, and the next experiment

* **Cheapest decision, no new GPU time.** Slot 05's full-package p768 arm. If |ΔCE(p768)| < ~0.023 bits/token
  (β·ln(9.29/7.71) at β\*), the real slope is below break-even and sharing is worth a GPU arm.
* **Direct test (GPU script written and CPU-tested, not submitted).** `harness/gpu/share10/arm.sh` with
  `arms/full-adj.env`:
  * The 16 MLPs are shared by adjacent pairs: 9,285,596 → 6,139,868 parameters, −2.52 MB of S at 3.2 bits per
    parameter, with FLOPs unchanged.
  * It uses upstream's sharing override and matches the train-a recovery run (same cfg).
  * At the epoch-32 evaluation (control 1.367305) it pays if the gap is < +0.0445 bits/token and still closing.
  * Cost: about 4 GPUs × 4.5 h ≈ 18 GPU-h. `arms/c40-adj.env` is an optional 2 GPU-h pipeline smoke test against
    slot 05's C40 control.
  * CPU-tested: the init strict-loads into `rx3.build_model` + `arch.install` with the pattern, and the shared
    tensors alias. Not tested: anything on a GPU (rx7q/fastmuon with aliased parameters, NP2 export of shared
    weights, the C++ engine, which needs one pointer per layer).
* If the slope turns out steep, this family is closed: the real model is capacity-bound, and unique parameters are
  what it pays for.
