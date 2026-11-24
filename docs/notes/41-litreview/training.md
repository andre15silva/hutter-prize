# 41 literature review — training recipes for a fixed small model trained very long, in-sample

_2026-11-24. Reading and reasoning only, no compute. 56 rows in `training.tsv`: 38 new papers read in full (method and
results sections), 13 partially, 4 abstract only, plus a deeper read of Nagel 2022 from the first-pass list. Caveat
on depth: most pages were read through a fetch tool that summarises the arXiv HTML. Where numbers lived only in
figures, the row says so. Local facts come from docs/notes/04, 26, 28, 33, 39, docs/landscape.md §5, and
p2l2x20's QAT log (`$HP_WORK/runs/04-qgap/full/arms/p2l2x20/train/log.jsonl`)._

**Exchange rate.** K = 46.6 MB of S per bit/token, so 0.01 bits/token = 0.466 MB. The 0.765 coder pass-through is
already inside K.

**Recipe facts used below.**
* Muon: lr 5e-4, wd 0.1, momentum 0.95, `match_rms_adamw`. AdamW: lr 5e-4, wd 0.01, betas 0.95/0.99.
* Optimizer batch 2^20 tokens: 545 steps per epoch in p2l2x20 (10,892 steps over 20 epochs).
* Muon's weight-decay timescale is τ = 1/(η·λ) = 20,000 steps ≈ 37 epochs at peak LR, and longer under the decay.

## (a) Map of the sub-field

Almost all training-recipe literature optimises one of two things: speed to a target loss, or held-out loss.
* **Speed.** Optimizers (Muon, SOAP, NorMuon, AdEMAMix), schedules (WSD, D2Z, cooldown shape), batch-size
  schedules, sequence-length warmup, importance sampling, growth (G_stack).
* **Held-out loss.** Data-constrained scaling, dropout, large weight decay, weight averaging, distillation, SAM.

Neither target is ours. Our model is capacity-bound, in-sample, and saturated:
* Fact-memorisation capacity flattens near 1,000 epochs [Lu 2024].
* Memorised bits plateau at a fixed bits/parameter [Morris 2025].
* Upstream's extra 500 bf16 epochs "brought almost no gain".
* Our QAT ties at 20 and 40 epochs (slot 04).

Speed-only methods are therefore worth ≈ 0. The two local facts that frame everything:
1. **The QAT run is the training run that matters.** A bf16 parent gain survives QAT at only ~20 % (parent2), and an
   uncooled parent that was 0.032 worse ended equal after QAT.
2. **Only changes that move the endpoint of the QAT run count.**

The literature has three such levers with some evidence:
* **Which optimizer runs QAT.** Optimizer rankings change under QAT, and Muon degrades more than Shampoo and AdamW
  [Vlassis 2025].
* **Iterate averaging against the rounding "noise ball".** [SWALP; SQWA; Catalan-Tatjer 2025; 2607.12360]
* **Sharpness.** [SAQ; SAM-pretraining 2026]

The memorisation-specific literature adds two findings:
* Muon is better than Adam at memorising rare (tail) items [2509.26030]. This argues for keeping Muon on VO/FFN.
* Forgetting between revisits is the binding mechanism [Jagielski 2022; AdEMAMix]. Here a token is revisited only
  every ~545 steps, while momentum 0.95 has a 13.5-step half-life.

Distillation, growth, pruning-from-larger and every token-reweighting scheme fail here for reasons stated in (c).

## (b) Top ideas for our setting

### 1. Average the last QAT epochs' latent weights, re-round, optionally a short low-LR fix-up (zero training to test)

* **Mechanism.** QAT with STE leaves latent weights jittering around rounding thresholds.
  * A normalised optimizer (Muon) keeps an η²-sized noise floor until the LR reaches zero [2607.12360, theory].
  * Low-precision SGD stalls in an O(δ) ball, while the running average of its iterates converges to the optimum
    [SWALP, quadratic theory; 8-bit CIFAR-100 VGG16 test error 29.59 → 26.65].
  * Our QAT ends at 0.025× peak, not 0. p2l2x20's train loss was still falling at that LR: mean 0.9845 → 0.9805
    nats/token over e16 → e20, at LR multiplier 0.078 → 0.025.
* **Evidence.**
  * SQWA averaged 7 two-bit checkpoints and re-quantised. That lost 6–11 points before fine-tuning, and ended
    above every individual checkpoint after 3–5 low-LR epochs (CIFAR-100 67.75 vs 65.6–66.4 %; ImageNet 69.34 vs
    67.4–68.3 %).
  * Catalan-Tatjer: LAWA at constant LR is worse in FP but matches or beats cooldowns at 3 bits (PTQ, 160M).
  * Against: LAWA and PMA gains shrink to "minor/mixed" once the LR has decayed [2306.03241, 2505.12082]. Hägele:
    SWA does not reach a proper cooldown.
* **Ceiling.** Upstream's fp32 stage moved 1.40948 → 1.40507 (−0.0044), the same end-of-QAT slack.
  0.0044 × 46.6 = **0.21 MB**. It is not additive with slot 40, which harvests the same slack by low-LR training.
  Realistic: 0–0.1 MB.
* **Not a repeat.** Slot 40 runs upstream's 1e-7 stage. Slot 39 mentioned EMA but measured nothing. Nobody has
  averaged QAT iterates.
* **Cheapest test.**
  * CPU: the milestones `train/milestones/e0016..e0020/model.tch` hold fp32 latent weights and scales (37.7 MB
    each). Average them (uniform, and EMA-weighted toward e20). Re-round with the trainer's quantiser and the same
    grid.
  * Strict eval: 1.4 GPU-h. NP2 export: CPU, 11 min.
  * If re-rounding costs CE, add 1 epoch of slot 40's low-LR stage, as SQWA does (≈ 4 GPU-h).
* **Kill line.** The averaged (plus optional fix-up) model is not ≥ 0.0005 bits/token better in strict eval than
  p2l2x20 (or slot 40's result) at ≤ +5 KB container.

### 2. A different optimizer for the QAT phase (Shampoo; keep Muon on VO/FFN as a second arm)

* **Mechanism.** The full-precision optimizer ranking does not carry over to QAT. Muon's fixed-norm orthogonalised
  step loses more to quantisation than Shampoo's, plausibly because it keeps moving every singular direction by the
  same amount near rounding thresholds.
* **Evidence.** Vlassis et al. 2025 [2509.23500], QuEST W4A4 QAT, 50M–1.5B, 20 TPP:
  * 4-bit effective-parameter factor ρ: Shampoo 0.879 ± 0.018, AdamW 0.863, Muon 0.852, SOAP 0.822.
  * Muon loses more accuracy relative to its own FP model than AdamW at every size (50M: −2.13 vs −0.87 points).
    Its absolute QAT loss is still lower than AdamW's.
  * Fantastic Optimizers and Benchmarking both find Muon's lead over matrix preconditioners shrinks at high
    data/param.
  * Counter-evidence: Muon's advantage on rare-item memorisation sits in VO and FFN [2509.26030].
* **Ceiling.** Shampoo's factor over Muon is ln(0.879/0.852) = 0.031 e-folds. Times β 0.12–0.20 bits/token per
  e-fold (slot 28/39) gives 0.0037–0.0062 bits/token = **0.17–0.29 MB** (optimistic). Their run is QAT from scratch
  with activations quantised at 20 TPP, and ρ's error bars overlap. Realistic: 0–0.15 MB.
* **Not a repeat.** Every QAT arm so far (slot 04, upstream) ran Muon with carried moments. Slot 39's items 2–3
  change the LR, λ and STE, not the optimizer.
* **Cheapest test.** Two 5-epoch QAT arms from parent2, sharing slot 39's 5-epoch control (≈ 6 GPU-h each):
  * (a) Shampoo on all matrices;
  * (b) Shampoo on QK and embeddings, Muon on VO/FFN.

  Fresh Shampoo statistics need a short warm-up of the preconditioner; reuse the 256 scale-init batches. Score on
  the S proxy with real NP2 bytes.
* **Kill line.** Neither arm beats the control by ≥ 0.002 bits/token-equivalent (≈ 93 KB) at 5 epochs. Or the
  20-epoch confirmation is < 0.0015 better than p2l2x20 at matched bytes.

### 3. Slow momentum against forgetting between epochs (AdEMAMix-style term in Muon and AdamW)

* **Mechanism.**
  * In-sample fitting over ~700 epochs is limited by forgetting: each token's gradient arrives once per ~545 steps,
    and in between, other data overwrites it.
  * Momentum 0.95 remembers ~13.5 steps. A slow EMA with β3 = 0.9999 (half-life ≈ 6,900 steps ≈ 13 epochs) adds up
    each token's consistent gradient across visits.
  * For Muon, orthogonalise m_fast + α·m_slow, with α and β3 warmed up as in AdEMAMix.
* **Evidence.**
  * AdEMAMix: a probe batch is forgotten more slowly than under AdamW. 1.3B on 101B tokens matches AdamW on 197B.
    The gain grows with training length. ViT multi-epoch training loss falls faster.
  * Semenov et al.: AdEMAMix is the best or most consistent optimizer as the horizon grows.
  * Jagielski: forgetting comes from interleaved data, and LR decay slows it.
  * Against:
    * Grokfast (the same slow-gradient filter) does not lower final training loss;
    * our endpoint is saturated, so "2× faster" may be worth 0;
    * no Muon + slow-EMA result exists.
* **Ceiling.**
  * In bf16 only: a parent gain of ~0.02 bits/token (beehive's e930 → e1344 scale) × 20 % retention =
    0.004 bits/token = **0.19 MB**.
  * Inside QAT it could be more, but there is no evidence: every 0.01 bits/token moved at the QAT endpoint is
    0.47 MB.
  * Realistic: 0–0.2 MB.
* **Not a repeat.** No slot changed the momentum structure. Slot 32's block changes were speed effects in the
  architecture, not the optimizer.
* **Cheapest test.**
  * Ladder fine-tune: slot 33's calibrated mode, k10/k20/k40, 16-epoch recovery plan, lr 5e-4, ≈ 1 GPU-h. One arm
    with the slow term vs ctl/ctl2, ln-N extrapolation.
  * If the band reaches ≤ −0.005 bits/token, run a 5-epoch QAT arm with the slow term (≈ 6 GPU-h).
* **Kill line.** The ladder's full-size prediction is > −0.003 bits/token, or ±2 SE straddles 0 after two seeds.

### 4. Sharpness-aware QAT (SAQ form: SAM on the quantised weights, perturbation every 4th step)

* **Mechanism.** A flatter QAT minimum tolerates coarser codes at equal CE. The size term could then push more
  weights to cheap even codes, so the gain would show up in bytes as much as in CE.
* **Evidence.**
  * SAQ: 4-bit ImageNet ResNet-18 71.6 vs LSQ 71.1, ViT-B/16 79.2 vs 78.0; top Hessian eigenvalue 6.3 vs 71.8.
    Cost +11 %.
  * SQuAT (BERT, abstract only): ~+1 % at 2–4 bits.
  * SAM pretraining (60M at high token budgets, the over-trained small regime): 2–3× less 4-bit loss increase (PTQ
    NF4). FP loss "worse or similar".
  * Against: all of this is held-out or PTQ evidence. SAM usually raises the training loss we are paid on.
* **Ceiling.** Closing 10 % of the 0.069 gap is 0.0069 × 46.6 = **0.32 MB**, optimistic. Realistic: 0–0.15 MB, and
  plausibly negative in CE.
* **Not a repeat.** No sharpness term was used in any QAT arm. Slot 39 rejected flatness only for the parent ("QAT
  endpoint does not depend on the parent").
* **Cheapest test.** One 5-epoch QAT arm from parent2 with SAQ, ρ = 0.05 (≈ 7 GPU-h), against slot 39's control.
  Read both ΔCE and Δbytes.
* **Kill line.** Proxy ΔS vs control > −90 KB at 5 epochs.

### 5. QAT schedule shape: linear-to-zero or sqrt cooldown, with higher AdamW β2

* **Mechanism.** The QAT run is a cooldown, cosine 1 → 0.025.
  * D2Z's advantage over a non-zero floor grows with tokens per parameter.
  * Linear beats cosine when both go to zero.
  * sqrt or lowered-linear (0.7) shapes balance bias and variance best.
  * Higher β2 during cooldown helps as much as choosing the shape.
* **Evidence.**
  * Bergsma 2025: D2Z vs 10× floor −1.6 to −2.8 % loss at 200 TPP, against +0.77 % at 20 TPP.
  * Dremov 2025 (210M): a shape spread of ~4 % in perplexity. Raising β2 toward 0.99999 consistently helps.
  * Schaipp 2025: tuned linear D2Z 2.9535 vs best 20 % cooldown 2.9660.
* **Ceiling.** Our floor is already 0.025 (vs their 0.1), and β2 touches only AdamW's ~10 % of weights. Guess 5–20 %
  of the D2Z effect: 0.1–0.4 % of 1.414 = 0.0014–0.0057 bits/token = **0.07–0.26 MB**. Realistic: 0.02–0.09 MB.
* **Not a repeat.** Slot 39 item 2 changes the QAT peak LR and λ schedule, not the decay shape or β2. Slot 40 adds a
  separate tail stage.
* **Cheapest test.** One 5-epoch QAT arm: linear to 0, AdamW β2 0.999 (≈ 6 GPU-h, shared control). Caution: short
  arms compress the schedule, so confirm at 20 epochs.
* **Kill line.** Proxy ΔS vs control > −50 KB.

### 6. Weight-decay timescale (Muon wd ×4 and ×0) — cheap, low prior

* **Mechanism.** Weight decay sets how far back the weights average.
  * Power Lines: the optimal τ/run falls as TPP^−0.5, ~0.01 at 1,000 TPP. Extrapolated to our ~37k TPP it is
    ≈ 0.0016; ours is ≈ 0.04. That says wd should be much larger.
  * D'Angelo: wd lowers final TRAINING loss in LLMs through a higher effective LR. Kim 2025: data-constrained
    optimum wd is 8–30× standard.
  * Against: those laws are single-epoch or held-out. A memorising multi-epoch run may want a long τ_epoch [Wang &
    Aitchison]. In a 20-epoch QAT, τ ≈ 37 epochs, so wd barely acts there.
* **Ceiling.** Power Lines' cost of a mis-set τ is ~0.2–1 % of loss: 0.003–0.014 bits/token. In bf16 only, × 20 %
  retention gives **0.03–0.13 MB**. Realistic: 0–0.1 MB.
* **Not a repeat.** wd was never varied in any slot.
* **Cheapest test.** Two ladder fine-tune arms (Muon wd 0.4 and 0), ≈ 1 GPU-h each. Run them in the same job as
  idea 3's ladder.
* **Kill line.** Neither arm's full-size prediction is ≤ −0.005 bits/token.

**Stacking.** Ideas 1–6 have realistic ceilings of 0.02–0.15 MB each:
* 1 and slot 40 overlap;
* 2, 4 and 5 are QAT arms that can share slot 39's control;
* 3 and 6 share one ladder job.

The whole family's realistic total is ≈ 0.2–0.4 MB. **Training recipes alone will not close the −0.8 MB.**
Together, 1 + 2 + 3 cost ≈ 15 GPU-h.

## (c) Attractive but failing here

| idea (sources) | why not here |
|---|---|
| Rho-1 selective tokens; focal / MiLe reweighting (2404.07965, 2310.19531) | The coder pays uniform CE on every token, so reweighting moves the optimum away from the target. MiLe's validation perplexity is worse at γ ≥ 1 and +0.1 % at γ 0.5 |
| Importance sampling (1803.00942), sequence-length warmup (2108.06084), batch-size warmup / critical batch (2505.23971), G_stack growth (2405.15319) | Speed only. The final loss is unchanged (SLW: 13.89 vs 13.89 at batch 512; G_stack: speed-up falls 53 → 31 % with tokens). We are saturated |
| Smaller optimizer batch, no accumulation (2507.07101) | Equal or better per token in single-epoch runs, but QAT length is saturated (20 = 40 epochs at matched bytes), so more steps per epoch should not move the endpoint. Only worth a ladder side-arm |
| Better bf16 parent by any recipe: D2Z, SOAP, NorMuon, LAWA (2502.15938, 2409.11321, 2510.05491, 2306.03241) | Parent gains survive QAT at ~20 % (slot 04). A 0.01 bf16 gain is ≈ 0.09 MB |
| Schedule-free, model soups, PMA (2405.15682, 2505.12082) | Substitutes for a cooldown we already have. Gains vanish at low LR |
| Dropout and strong regularisation for multi-epoch training (2305.13230, 2305.16264, 2509.14786) | They fight overfitting on held-out data. In-sample there is nothing to overfit |
| Distillation, any form (2502.08606, 2106.05237, 2311.07052, 2509.14786) | What differs from slot 26, and why it does not matter: **teacher size**: optimal ≈ 2.5× the student; slot 26's 5.3× and ensemble teachers bracket it, and all were neutral or worse. **Logit vs feature**: no in-sample evidence for feature KD, and the hard label is the target. **On-policy** (GKD): irrelevant, since the student is scored teacher-forced on fixed bytes, with no exposure bias. **Patient, consistent teacher** (FunMatch, 9,600 epochs): its gain needs augmentation that makes the target unbounded, and a fixed stream has none. Busbridge: supervised overtakes distillation at enough tokens; we are at ~37k TPP |
| Grow-and-prune / train-large-then-compress / Minitron / Sheared LLaMA (2002.11794, 2407.14679, 2310.06694) | They save tokens or compute, which we do not lack. A better parent from a larger model is erased by QAT (~20 % retention), and slot 28 put today's width at the S optimum |
| Linear over-parameterisation, ExpandNets / Arora (1811.10495, 1802.06509) | A generalisation and acceleration effect in CNNs: expanded nets had HIGHER train error under label noise. Transformer QK and VO are already factorised. The collapsed layer still needs a full QAT |
| Wide-sparse at equal non-zeros (2309.08520) | 1.6× effective parameters at 50 % sparsity is ln 1.6 × 0.15 = 0.07 bits/token ≈ 3.3 MB, but the zero mask over 2× the positions costs ≈ 1 bit each (≈ +2.3 MB/copy, 4.6 MB of S), plus 2× wider CPU matmuls |
| QuantNoise partial quantisation (2004.07320) | Beats a weak QAT (int4 gap 86 %). Ours is ~5 % and saturated |
| Grokfast (2405.20233) | Accelerates generalisation. The paper reports final train loss unchanged |
| Quantisation-friendly parent via SAM / large LR / short anneal (2605.02105, 2510.06213) | PTQ evidence. Our QAT endpoint ignores parent quality, so only SAM inside QAT (idea 4) is live |

## (d) Open questions

1. **Is the QAT endpoint optimizer-dependent at all?** All QAT evidence here comes from Muon with carried moments.
   If ideas 2–4 all land within noise, the endpoint is set by the int4 capacity alone (QAT scaling law: weight error
   grows with tokens as D^0.16), and recipe work should stop.
2. **Does "20 % retention" hold for capacity-type parent gains,** not just cooldown-type ones? parent2 vs recovery
   and cooled vs uncooled are both schedule effects. A parent that is better because it memorised more (e.g.
   beehive e1344 vs e930) has never been taken through QAT. Upstream's `a3_run.sh` arm did this, but its result is
   not recorded. This decides whether ideas 3 and 6 are worth anything in bf16.
3. **How much does Muon jitter at the end of QAT?** Slot 40's code-flip count between e19 and e20 answers whether
   ideas 1 and 2 have a mechanism.
4. **Is slot 33's ladder calibrated for optimizer changes?** It was calibrated on width, prune, window and tie
   changes in fine-tune mode. An optimizer change may extrapolate differently in ln N.
5. **Fixed vs reshuffled epoch order.** Jagielski finds deterministic order forgets less, while Tirumala finds order
   effects of ~1e-3. Untested on our stream and probably tiny, but a ladder side-arm costs nothing.
6. **Hard-token tails.** Muon's tail-memorisation advantage implies rare-token CE carries much of the remaining gap.
   A per-frequency-bucket CE breakdown of p2l2x20 vs parent2 (CPU-side, from strict-eval logits) would show where
   the 0.069 int4 gap lives, and which of ideas 2–4 can reach it.
