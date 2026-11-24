# 41 / qat — low-bit QAT of small, heavily trained networks

_2026-11-24. Reading only, no compute. 54 papers in `qat.tsv`: 51 new (38 full, 13 partial) and 3 from the
already-read list re-read more deeply (Nagel 2022, ParetoQ, compute-optimal QAT). "Full" means the method and results
sections were read through arXiv HTML or ar5iv. Exchange rate used throughout: K = 0.765 × 487,298,491 / 8 = 46.6 MB
of S per bit/token, so 0.001 bits/token = 46.6 KB of S. Local facts come from notes 04 and 39, board/slots/40 and
board/log.md (slot 40's flip count)._

## (a) Map of the sub-field

The literature splits into six families:

* **Quantiser parameterisation.** The base is LSQ, with STE and a learned step; ParetoQ/SEQ, StatsQ and BBQ are
  variants.
* **Gradient estimators beyond STE.** Soft or annealed rounding (DSQ, StableQAT, RelaxQAT, HESTIA), Hessian-scaled
  STE (EWGS, JacQuant), and proximal or mirror-descent methods (ProxQuant, Ajanthan).
* **End-of-training dynamics.** Oscillation of codes across rounding thresholds, and the fixes for it: dampening,
  iterative freezing, EMA rounding, transition-rate schedules, and weight averaging (Nagel, OFQ, TetraJet,
  Lee 2024, the YOLO EMA paper, SQWA).
* **Rate-aware training for entropy-coded weights.** Soft-to-hard, Oktay, ECQ/ECQx and BackSlash, plus
  information-theoretic PTQ (Choi, Gao, WaterSIC).
* **Bit allocation.** HAWQ, Bayesian Bits, VBQ.
* **Low-bit pretraining and scaling laws.** BitNet-likes, Quartet, Chen's QAT law, compute-optimal QAT, Thomassen.

Four messages are consistent across almost all of them:

1. **Method gains concentrate at ≤ 2–3 bits and short QAT budgets, and shrink to about 0 at 4 bits.** At 4 bits on
   ResNet, EWGS scores 70.6 against LSQ's 70.7. StableQAT's gain shrinks with budget. JacQuant's gain stays flat as
   training goes on.
2. **Quantisation error grows with tokens per parameter and falls with model size.** Chen: weight error ∝
   D^0.161 / N^0.359. Linger & Lose: int4 keeps 0.89 of fp16 knowledge capacity at 2.5 M parameters.
   * Extrapolating Chen's law to our 6 M model at 37 k tokens per parameter predicts about 4× the relative weight
     error of their smallest run.
   * So a large gap is the expected price of the bits, as note 39 argued.
3. **Uniform grid + entropy coding + a rate term is already near the rate-distortion optimum for scalar codes.**
   Choi, Gao and WaterSIC agree; WaterSIC proves a gap of 0.255 bits/weight to the bound.
4. **Transformers oscillate far more than CNNs at 4 bits, and the last iterate of a QAT run is noisy.** DeiT-T has
   6.7 % oscillating weights against ResNet-18's 0.13 % (Huang 2023).
   * This is the one family whose premise we can see in our own data. Slot 40 measured that 5.42 % of p2l2x20's codes
     flip in its last epoch.
   * The flips over e15→e20 sum to about 35 %, but the net change over those epochs is only 10.4 %.
   * Our cosine schedule stops at 0.025× (lr ≈ 1.25e-5), never at 0.

No paper studies QAT in an in-sample, memorisation-bound regime with entropy-coded weights. The closest are Linger &
Lose (2.5–50 M parameters, synthetic memorisation) and Physics of LMs 3.3 (already read). One consequence of our regime
is useful: **training loss is the deployed loss.** So literature gains reported on training loss, or attributed to
"generalisation" from averaging, are not discounted for us. Gains that come only from flatness or generalisation
transfer only if the training loss also improves.

## (b) Top ideas for our setting

### 1. Settle the end-of-QAT oscillation: anneal to zero code-flips (EMA re-rounding, then freezing or LR → 0)

* **Mechanism.** The deployed codes are one arbitrary snapshot of an oscillation. About 5 % of codes are still
  flipping per epoch when QAT stops at a non-zero LR. Three fixes from the literature:
  * Re-round each weight from the time-average of its latent: Q-EMA, SWA, or Nagel's "rounded EMA of the integer
    value".
  * Freeze weights as their flip frequency crosses an annealed threshold.
  * Schedule the transition rate (TR, the share of codes that change level per update) itself to 0.

  All three leave the size term on, so codes can also settle onto the cheaper grid points.
* **Evidence.**
  * **Lee et al. 2024 (TR scheduling).**
    * TR scheduling gains +0.8 on MobileNetV2 4/4 and +1.4 on DeiT-T 3/3.
    * Their ablation of the *final* TR is the closest analogue to our state. Final TR 0 gives 65.61, 1e-4 gives
      64.63, and 1e-3 gives 62.12.
    * Our TR at the end is 5.42 % per 545 updates ≈ **1e-4 per update**.
  * **TetraJet (Q-EMA, β 0.998).** On DeiT-T it closes 28 % of the MXFP4 gap (5.17 → 3.73). It works in transformers,
    where Nagel-style freezing collapsed (16.45).
  * **YOLO EMA (α 0.9999).** It closes 20 % of the 4-bit gap (20.6 → 22.1 against FP 28.0).
  * **Nagel 2022.** Freezing gains +1.1 at 4 bits on MobileNetV2, but part of that runs through BatchNorm.
  * **OFQ.** Its freezing variant (CGA) is worth only +0.05 at 4 bits on top of StatsQ. This is the low end.
  * **2510.06213.** Averaging along the trajectory lowers quantisation error better than cooldowns. Its results are
    PTQ.
  * **Upstream's own chains.** Both ended with a tiny-LR stage after QAT, and both moved:
    * neif 2.0: −0.0044 bits/token (QAT-phase → strict; our arithmetic share of that is ≤ 0.0003);
    * beehive: −0.0031 after 1 epoch at lr 3e-6.

    The mechanism behind those moves was never identified (slot 40's open question).
* **Ceiling.**
  * The literature range at 4 bits is ≈ 3–30 % of the gap. Given our long QAT and decayed LR, take the low end,
    3–10 %: 0.069 × (0.03–0.10) = 0.0021–0.0069 bits/token × 46.6 MB = **0.10–0.32 MB**.
  * Upstream's unexplained end-stage moves (0.003–0.004) would be 0.14–0.19 MB if this is their cause.
  * A possible byte saving from fewer stray odd codes is not counted.
* **Why it is not a repeat.**
  * Slot 40 runs upstream's 07_fp32 stage at lr 1e-7. By slot 40's own LR-integral estimate, that moves ~0.1 % of
    codes in 2 epochs, so it cannot settle a 5 %-per-epoch oscillation.
  * l2x40 continued QAT at the normal schedule, which also ends at 0.025×.
  * No arm has ever averaged latents, frozen codes, or taken LR or TR to 0.
* **Cheapest first test.**
  * **(i) CPU plus evals, ≈ 3 GPU-h.** p2l2x20's milestones e0016–e0020 each hold the latent `model.tch` (37.7 MB).
    * Variant A: average w/s in code units across the five milestones, round and clamp with the e20 scales.
    * Variant B: take each weight's majority code.
    * For each variant: strict eval (≈ 1.4 GPU-h, or the k40 rung first) and NP2 export (CPU, 11 min); score ΔS with
      the proxy.
  * **(ii) Only if (i) passes, ≈ 9 GPU-h.** A 2-epoch finish from p2l2x20 with the optimizer moments and the size term
    kept. LR goes linearly from 1.25e-5 to 0, with Nagel freezing (flip-frequency EMA m = 0.01, threshold cos
    0.04 → 0.01) or Q-EMA rounding. Then strict eval and export.
  * Read slot 40's f16s2 result first: if the 1e-7 stage already gives ≤ −0.001, (ii) is the natural follow-up.
* **Kill line.**
  * (i) Strict CE improves by < 0.0005 bits/token at ≤ +2 KB container.
  * (ii) ΔS ≥ −50 KB at real NP2 bytes against p2l2x20.

### 2. End-to-end binary re-choice of the oscillating weights (AdaRound-style, in-sample loss + rate)

* **Mechanism.** For the weights that oscillated over e15–e20, the floor and ceil codes are near-ties under the local
  gradient. Their joint choice is a combinatorial problem that nearest-rounding of any single iterate (or of an
  average) does not solve.
  * Parameterise each such weight by AdaRound's rectified sigmoid h ∈ [0, 1] between its two adjacent codes, with all
    other codes and scales frozen.
  * Optimise the full in-sample CE plus λ · C1 rate, annealing AdaRound's β regulariser so that each h ends at 0 or 1.
  * In-sample, any training-loss gain is a deployed gain.
* **Evidence.**
  * Nagel 2022, Table 3 (3-bit MobileNetV2 training loss): baseline 1.3566; random re-sampling of the oscillating
    weights 1.3547 ± 0.0053; **binary optimisation of the same set 1.3070 (−3.7 %)**.
  * AdaRound: 48 of 100 random roundings of one ResNet-18 layer beat nearest; the best is 63.06 against 52.29.
  * "Understanding QAT" (2606.09012): local, layer-wise rounding objectives choose grid points outside the low-loss
    basin, and end-to-end gradients fix this. That is exactly why slot 35's GPTQ re-rounding lost.
* **Ceiling.**
  * Optimistic: 1 % of CE = 0.014 bits/token ≈ 0.66 MB. Not credible: Nagel's 3.7 % is at 3 bits, on depthwise CNNs,
    with BatchNorm.
  * Realistic: 0.1–0.3 % of 1.414 = 0.0014–0.0042 bits/token ≈ **0.07–0.20 MB beyond idea 1**. It uses idea 1's
    output as its starting point, so the two overlap.
* **Why it is not a repeat.**
  * Slot 35 re-rounded *all* weights with a *layer-wise* MSE objective, after co-adaptation.
  * Slot 31 predicted the low bits from data gradients for coding, not for choice.
  * Slot 39 #3 mentions "PV-style code moves". This is its concrete, narrow form; the lead should count it once.
* **Cheapest first test (≈ 5 GPU-h).** After idea 1 (i):
  * The oscillating set O = weights whose code changed in any of e15→e20. 0.96 M changed net. The count including
    weights that flipped and came back is not measured; it is at most the ~3.2 M summed flips.
  * Run 1 epoch optimising h on O (Adam, lr ~1e-2 on V, β 20 → 2) with the C1 term at p2l2x20's λ, then harden.
  * Strict eval and NP2 export.
* **Kill line.** < 0.001 bits/token-equivalent ΔS beyond idea 1's best variant, at real bytes.

### 3. QAT in the compensation regime: low peak LR, and a separate LR for embedding/unembedding

This is a pointer to slot 39 #2, with new evidence. **Do not count it twice.**

* **Mechanism.** Same as slot 39 #2: our QAT re-warms to the pretraining peak (5e-4, Muon), which forces it to
  re-learn instead of compensate.
  * New: Linger & Lose locate low-bit knowledge collapse in tiny memorisation-bound models in the output head.
  * Dividing the head's LR by 10 prevented the collapse in from-scratch training.
* **Evidence for.**
  * At 3/4 bits, every LLM QAT recipe uses a low QAT LR:
    * ParetoQ: 1e-5, which is 250× below pretraining;
    * LLM-QAT: 2e-5;
    * BitDistiller: 8e-6;
    * EfficientQAT: 1e-5.
  * LSQ uses 0.1× the FP LR, and LSQ also lowers weight decay at low bits. Upstream keeps Muon wd 0.1; this is
    untested here.
* **Evidence against.**
  * Chen: QAT from scratch is LR-insensitive between 5e-4 and 4e-3.
  * Thomassen: at INT4 below 50 M parameters, with Muon, the schedule shape is in the noise.
  * 2510.06213: high LR finds flatter minima that quantise better.
  * Neif 1.0's low QAT LR (6.25e-5) lost to beehive's 5e-4, though as part of a bundle.
* **Ceiling.** 0–0.2 MB, unchanged from slot 39.
* **Cheapest first test.** Slot 39 #2's arms, plus one arm at 5e-4 with the embedding/unembedding/prior-head LR × 0.1,
  sharing its control. The extra arm costs ≈ 5.5 GPU-h.
* **Kill line.** As in slot 39 #2.

### 4. Quant-Noise: quantise a random subset during QAT, annealed to the full set (low prior)

* **Mechanism.** In each forward pass, only a random fraction p of rows or blocks is fake-quantised. The rest pass in
  float and get unbiased gradients. Anneal p → 1 so the endpoint is fully quantised and co-adapted.
* **Evidence.** On a 16-layer Transformer LM at int4 (Wikitext-103), QAT scores 34.1 ppl against Quant-Noise's 21.8,
  with FP at 18.3. On EfficientNet int8, p = 0.8 beats p = 1 (80.92 vs 80.64).
  * But its QAT baseline is 2020-era and weak: int8 QAT is *worse* than PTQ there.
  * No modern LSQ-level comparison exists.
* **Ceiling.** At most 5 % of the gap: 0.0035 bits/token ≈ **0–0.15 MB**. Probability of any gain is low (≈ 15 %).
* **Why it is not a repeat.** Nothing in slots 04, 26 or 35 changes which weights are quantised during training.
* **Cheapest first test.** A 5-epoch arm from parent2 with p going 0.5 → 1 over the first 60 % of epochs, against
  slot 39's shared 5-epoch control (≈ 5.5 GPU-h).
* **Kill line.** < 0.003 bits/token-equivalent on the proxy at 5 epochs (≈ 140 KB).

**Stacking.** Ideas 1 and 2 address the same oscillating set and are partly the same gain: ≈ 0.15–0.4 MB together, at
their realistic ends. Idea 3 is already in slot 39's stack, and idea 4 is a long shot. Even at the optimistic ends,
the QAT literature does not supply the −0.8 MB on its own.

## (c) Attractive but fails here

| idea (papers) | reason |
|---|---|
| Gradient estimators beyond STE: EWGS, DSQ, StableQAT, JacQuant, HESTIA, RelaxQAT, ProxQuant, mirror descent, Bop, BLAQ | Gains are about 0 at 4 bits on ResNet (EWGS 70.6 vs LSQ 70.7) and shrink with QAT budget (StableQAT, JacQuant). The rest are ≤ 2-bit or binary only. Our QAT is saturated at 3.2 bits |
| StatsQ fixed scales (OFQ) | Replaces scales that our size term co-optimises. LLM-QAT found StatsQ worse than MinMax for LLMs |
| QK reparameterisation (OFQ) | Conflicts with QK-norm. Its gain at 4 bits is +0.32 on DeiT-S |
| Oscillation as a regulariser (2502.00490) | Worse than QAT at the target bit width (3-bit 49.34 vs 54.08) |
| Dampening regularisers (Nagel, OBR, CEWT) | Same target as idea 1 but slower (+33 % time, Nagel) and roughly equal to freezing. CEWT is 1–2-bit only and raises entropy by Gaussianising |
| Code-entropy-maximising grids (BBQ) | Maximises code usage, the opposite of what an entropy-coded container wants |
| Learned mixed precision (HAWQ-V3, Bayesian Bits, VBQ) | No matched-size win over uniform 4-bit (Bayesian Bits 68.21 vs LSQ 68.38). Int8/8-bit groups are not deployable and cost 16 bits of S each. The size term with entropy coding already allocates bits per weight |
| Rate terms in the loss (BackSlash, Oktay, soft-to-hard) | Already upstream's C1 term. Oktay's DFT gain is conv-specific, and transforms are a retired family (slots 23, 35) |
| Forward-pass entropy-constrained rounding (ECQ/ECQx) | No comparison with uniform QAT + rate in the loss. Already slot 39 #3; low prior |
| Information-theoretic PTQ (WaterSIC, Choi, Gao, NWC) | Layer-wise local objectives fail after co-adaptation (slot 35, 2606.09012). Per-column steps equal what LSQ per-channel scales learn. Confirms the ≤ 0.59 MB ceiling of the code-form family |
| QAT + KD from the FP parent (BitDistiller, LLM-QAT, LSQ-KD) | Slot 26: no realistic arm helps in-sample |
| Resource-efficient QAT (EfficientQAT, QUASAR) | Built for short or blockwise budgets. Scale-side refits lost to the weight-level size term (slot 04, +588 KB) |
| Ternary / low-bit from scratch (BitNet, 1.58-bit small models, continual 1.58, Spectra 1.1, Quartet) | Small ternary models need about 2× hidden size, and CPU time is binding. Training precision is irrelevant, since offline compute is free |
| Progressive freezing by magnitude or layer (INQ, PROFIT) | Superseded by QAT. PROFIT's gain runs through BatchNorm |
| Pruning instead of bits (Kuzmin) | Quantisation wins at > 3 bits per value. The size term already zeroes 26 % of codes |
| SWALP / SQWA averaging as such | High-precision averages; re-quantising below 8 bits loses. Gains are mostly held-out generalisation. Only the re-round-the-average form survives, as idea 1 |
| Quantisation-correction affine (YOLO QC) | Per-output-channel scales cost ≈ 40 k × 2 B × 2 copies ≈ 160 KB of S, and must earn ≥ 0.0034 bits/token. YOLO's gain runs through BatchNorm |
| Phase-in or λ ramps (continual 1.58-bit) | Phase-in had no lasting effect at 1 B. Mild evidence against λ-ramp schedules |

## (d) Open questions

1. **How large is the epoch-to-epoch CE jitter at the end of QAT?** QAT-phase evals of p2l2x20's e16–e20 on the k40
   rung (≈ 1 GPU-h) bound idea 1 directly.
   * Jitter of ≥ 0.002 means a snapshot effect worth chasing.
   * Jitter of < 0.0005 kills ideas 1 and 2 before any training.
2. **Where does the 0.069 gap live, by tensor group?** Evaluate p2l2x20's *latent* (unrounded) weights against the
   rounded ones, one group at a time: embeddings, unembedding/prior head, attention, KDA, MLP.
   * Linger & Lose predicts the head.
   * This decides whether a group-specific LR, λ or allocation is worth testing.
3. **Do the oscillating weights sit disproportionately on odd↔even code boundaries?** The size term empties odd codes.
   If they do, the rate term itself drives part of the oscillation, and a hysteresis on the rate gradient (or freezing)
   could save bytes as well as CE.
4. **What did upstream's two end stages actually change?** neif 2.0 moved −0.0044 and beehive −0.0031. Count the codes
   that differ between the QAT end and the fp32 end, if upstream's checkpoints can be rebuilt. Slot 40's f16s2 job
   partly answers this.
5. **Is there any published gain at ≥ 3 bits that survives a saturated QAT budget?** None was found. Every
   estimator-side gain shrinks with budget, which is why the ranking above favours end-of-run interventions over
   changes to the estimator.
