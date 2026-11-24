# 41 / arch — architectures with lower loss per STORED parameter (literature review)

_2026-11-24. Reading only, no compute beyond local arithmetic. 51 new papers plus 2 re-reads; every row with its
numbers is in `arch.tsv`. Read depth: 12 full, 37 partial, 2 abstract-only (DenseFormer and hyper-connections, whose
numbers come from the AttnRes and MUDDFormer ablations). "Full" means the method and results sections were read
through arXiv HTML or the PDF text. Reads were done with a summarising fetch tool, and about 30 of the partial reads
came from cheaper reader subagents that cover the main results tables but not the appendices. Spot-check any number
before spending GPU-hours on it._

**Exchange rates used.** K = 46.6 MB of S per bit/token, so 0.01 bits/token is 0.466 MB. One container byte costs
2 bytes of S. The parameter elasticity is β = −dCE/d ln N_eff = 0.12–0.17 bits/token per e-fold, from the slot 08 tie
and slot 28. The container is 3,483,102 B for p2l2x20 (3.0 bits/weight). The MLPs are 67 % of it, the KDA
projections and gates 24.5 %, and the attention projections 4 % (slot 03).

## (a) Map of the sub-field

* **Most published architecture gains are measured per FLOP or per training token, not per stored parameter.**
  Three families lose outright once parameters are priced:
  * Memory layers and product keys (PKM, Memory+).
  * Hashed n-gram and over-tokenised embeddings (Engram, OE, SCONE, the BLT hash tables).
  * MoE, which at small scale is worse per total parameter: dense is optimal below ~500 M parameters
    [Abnar 2501.12370], and MoE has 1.3× less capacity per total parameter [Physics 3.3].
* **Byte-level hierarchies spend more parameters to save FLOPs** (MegaByte, SpaceByte, BLT, H-Net, hourglass). Their
  comparisons are compute-matched.
* **Parameter sharing** (ALBERT, Universal Transformer, MoEUT, relaxed recursive transformers, MobileLLM's block
  repeat) is the classic per-parameter lever. Its gain shrinks as training gets longer: MobileLLM's repeat is worth
  +1.1 at 0.25 T tokens and +0.7 at 1 T. Slots 08, 10 and 25 already measured it here: tie −1.06 MB worse, cycle
  sharing worth r = 1.19, loops 25–50 KB/h.
* **Two families do add quality at almost no stored parameters:**
  * richer depth wiring (DenseFormer < hyper-connections < AttnRes ≈ MUDDFormer; value residual);
  * richer attention scoring (selective attention, multi-token attention, Diff attention, FoX, PaTH).

  Their evidence comes from 33 M–1 B models trained for 17–2,000 tokens per parameter, so learning-speed effects are
  mixed in.
* **The linear-attention line has converged on gated delta rules.** The order is DeltaNet → Gated DeltaNet → KDA,
  with RWKV-7, DeltaProduct, log-linear attention and Titans as compute-heavier relatives. The leader's 3:1
  KDA:attention block is the published optimum [Kimi Linear, ablation 5.65 at 3:1]. Hybrid sweeps put the attention
  share at 10–25 % [Mamba-2].
* **Capacity results settle what can and cannot be bought.**
  * Memorisation saturates at 2–3.6 bits per parameter for every architecture [Physics 3.3 at 1000 exposures;
    Morris 2505.24832].
  * Doubling precision adds only about 9 % of capacity (bf16 3.51 → fp32 3.83 bits/param).
  * The total stored bits for N facts stay at Θ(N) whatever the parameter/precision split [Kajitsuka 2409.17677;
    Nichani 2412.06538].
* **One mechanism stands out as both per-parameter and growing with data: training-time weight sparsity at a fixed
  non-zero count** [Frantar 2309.08520]. Sparse-wide models equal dense models 1.6–2.6× larger, and the advantage
  does not shrink with more data.

**The frame this sets for us.**
* **Our transformer is not a memoriser.** Its code is ≈ 1.41 bits × 487 M tokens ≈ 690 Mbit, about 20× the
  9.3 M × 3.6 = 33 Mbit capacity bound. On Morris's double-descent picture that is deep in the generalisation regime.
  Removing parameters cost ≈ 8.9 bits each (slot 28), which is impossible for memorised content (≤ 3.6).
* **So pure memorisation never pays.** A stored bit must earn ≥ 2/0.765 = 2.6 bits of transformer CE. Memorisation
  earns ≤ 0.22 bits per stored bit in bf16 and ≈ 0.25 in int8.
* **What counts is how much reusable structure, and how much in-context exploitation, each stored bit buys.** That
  is why changes in depth wiring and attention scoring are the relevant families. "Capacity-raising" architectures are
  not.

## (b) Top ideas for our setting

### 1. Sparse-wide MLP at fixed container bytes (training-time sparsity, not post-hoc zeroing)

* **Mechanism.** Widen the MLP hidden layer (×2, 1024 → 2048) and train the weights to a target sparsity: 50–75 %
  unstructured, or 4:8 structured.
  * Use gradual magnitude pruning interleaved with the int4 QAT size term, so the entropy-coded container stays at
    today's bytes.
  * The zeros are cheap but not free under NP2's entropy coder. A zero mask costs H(S) bits per position.
  * Frantar's law says each surviving weight is worth more in a wider sparse layer than in a dense one.
* **Evidence.**
  * Frantar et al. (T5/C4, 1.3–85 M non-zeros, up to 65 B tokens): at equal non-zeros, sparse equals a dense model
    1.59× larger at 50 % sparsity, 2.16× at 75 % and 2.63× at 87.5 %. n:m patterns give 2:4 1.56×, 4:8 1.67× and
    2:8 1.81×.
  * The sparsity term does not interact with data, and the optimal sparsity rises with tokens per non-zero. Our
    37 k tokens/param is the extreme case.
  * Sparse-IFT (GPT-3 Small, at equal FLOPs and non-zeros): 33.8 → 34.7 average at 75 %.
  * Panferov 2506.01863: capacity factors multiply across sparsity and quantisation.
  * Against it: Harma 2405.20935 finds the sparsity and quantisation errors are non-orthogonal, up to +13 % ppl
    beyond additive, when quantised after pruning. So pruning has to happen inside QAT.
* **Arithmetic** (bits per effective parameter, Frantar's T5 coefficients):
  * nonzero-value entropy 3.21 bits, from slot 03 (3.2 bits/weight at 26 % zeros);
  * cost per position = H(S) + (1−S)·3.21;
  * effective params per position = (1−S)·g(S).

| form | bits/position | effective/position | bits per effective param |
|---|---:|---:|---:|
| dense (S = 0) | 3.21 | 1.00 | 3.21 |
| today, if its 26 % zeros count as sparsity | 3.20 | 0.925 | 3.46 |
| 50 % unstructured | 2.60 | 0.794 | 3.28 |
| 75 % unstructured | 1.61 | 0.540 | 2.99 |
| 87.5 % unstructured | 0.94 | 0.329 | 2.87 |
| 4:8 structured (mask log2 C(8,4)/8 = 0.77 bits) | 2.37 | 0.835 | 2.84 |

* **Ceiling.**
  * The table gives 7–18 % fewer bits per effective MLP parameter, i.e. ×1.07–1.22 effective MLP parameters at equal
    bytes.
  * The MLP holds 68 % of the parameters, so that is 0.048–0.134 e-folds. At β 0.12–0.17 this is 0.006–0.023
    bits/token, or **0.27–1.06 MB of S**.
  * After the non-orthogonality discount and partial QAT retention, the **realistic figure is 0.1–0.4 MB**.
* **Binding risk: run time.**
  * A ×2-wide MLP-up with a dense kernel adds ≈ 5–7 h, against 5.3 h of headroom. MLP time is ≈ 0.65 h per layer
    pass, and down is already cheap because ReLU² leaves 19.6 % of activations dense.
  * It therefore needs an n:m (4:8) int4 kernel that skips the zeros at about today's MAC count. 4:8 is also the best
    row in the table.
* **Not a repeat.**
  * Slot 03 zeroed weights after training without retraining (+18 % CE).
  * Slot 28 widened dense (bytes +50 %).
  * Slot 04 moved λ at fixed width.
  * Slot 23 changed the code grid.
  * Nobody has traded width against trained sparsity at fixed bytes.
* **Cheapest first tests.**
  * (i) CPU, ≈ 1 day of engineering: benchmark a 4:8 int4 × int8 AVX2 kernel (pshufb gather inside 8-lane groups)
    for 192 → 2048 against today's dense 192 → 1024. This decides feasibility before any GPU time.
  * (ii) Slot 33 ladder fine-tune at k10, ≈ 1–2 GPU-h per arm, 3 arms. The ladder is calibrated on exactly this mode
    (widen w15 and Fisher-prune arms).
    * Widen ×2 function-preserving, with the new units zero-initialised.
    * Prune the MLP to 50 % unstructured, or to 4:8, over the middle half of training [Jin 2501.12486 schedule], with
      the size term on.
    * Arms: ctl, sw50 and sw4:8. Compare at matched entropy-coded bytes.
* **Kill lines.**
  * (i) The kernel adds > 1.5 h of engine time for the full stack.
  * (ii) The ladder-predicted full-scale gain at matched bytes (±1 %) is < 0.003 bits/token (≈ 140 KB).

### 2. Selective attention in the 4 softmax layers (zero parameters; may also free attention time)

* **Mechanism.** One head's logits are passed through ReLU and summed over the sequence. The result is subtracted from
  later queries' logits, so tokens that earlier tokens "selected away" stop drawing attention. It adds no parameters
  and is function-preserving with a zero-initialised scale.
* **Evidence.**
  * Leviathan 2410.02703, C4: log-ppl 2.96 → 2.90 at 33.6 M parameters and 2.68 → 2.63 at d = 12, about
    2,000 tokens/param.
  * It matches standard attention with ~2× the heads and parameters.
  * At equal ppl it needs 5–8× less attention memory, or 16–47× with a memory loss.
  * The neighbouring zero-parameter scorers all show 1–3 % ppl at 360 M–1.4 B: MTA 11.25 → 10.91, FoX 7.49 → 7.25,
    Diff 3.087 → 3.062. FoX's gain shrinks with tokens.
* **Ceiling.**
  * Only 4 of the 16 mixers are softmax attention. If ~2 % of loss scales with their share (25 %), that is
    0.005 × 1.41 = 0.007 bits/token = **0.33 MB** (optimistic).
  * With an over-training discount of 0.3–0.5×: 0.1–0.16 MB.
  * Pruning masked keys could also free part of the 4 × 1.48 h of attention proper. If ~3 h are freed, slot 25's
    loop pays 25–50 KB/h for them, i.e. 75–150 KB.
  * **Realistic total 0.1–0.3 MB.**
* **Not a repeat.**
  * Slot 20 changed the window length, not the scoring.
  * Slot 32 tried convs on q/k/v and output gates, not logit-level selection.
* **Cheapest first tests.**
  * CPU: from the shipped model, measure the attention mass on keys that a ReLU-cumulative selection would mask, i.e.
    how much KV is prunable at no CE cost.
  * Ladder fine-tune at k10 with a zero-init selection scale, ≈ 1 GPU-h. This insertion route underestimates
    learning-speed effects but fairly measures a capacity effect.
* **Kill line.** The ladder-predicted gain is < 0.002 bits/token **and** less than 30 % of KV is prunable at equal CE.

### 3. Multiway depth wiring: a separate AttnRes mixture for the value stream (plus value residual)

* **Mechanism.** The leader's AttnRes builds one depth mixture per sublayer input, and q, k and v are projected from
  that one mixture.
  * MUDDFormer's ablation shows that separate (multiway) aggregators for the Q, K, V and residual streams add
    measurably over a single dynamic aggregator, and that the V stream matters most.
  * ResFormer's value residual (V_n += λ·V_1) is the cheap special case.
  * Both cost a d-vector or a scalar per layer: ≈ 3–6 k numbers, under 10 KB per copy.
* **Evidence.**
  * MUDDFormer 2502.12170, 405 M, Pile ppl: dynamic dense 11.09, multiway dynamic 10.83, full 10.77. Removing the V
    aggregator costs the most (11.05). Parameters +0.22 %.
  * ResFormer 2410.17897, 82 M: valid loss 2.739 → 2.705 (learnable λ), against DenseFormer 2.722. It claims equal
    loss with 16 % fewer parameters.
  * AttnRes 2603.15031: an input-dependent query gives 1.737 → 1.731 (at d×d parameters, too many for us unless
    low-rank).
* **Ceiling.**
  * If ResFormer's 16 % parameter-equivalence held: 0.15 × ln 1.16 = 0.022 bits/token = 1.0 MB. That is an
    implausible upper bound, because AttnRes already captures part of it and the regimes are 17–250 tokens/param.
  * **Realistic 0.05–0.2 MB.**
* **Not a repeat.** No slot has changed the AttnRes form. Value embeddings are token tables, not V_1 (upstream
  attributes them to the value-residual idea but did not implement V_1).
* **Cheapest first tests.**
  * Function-preserving insertion on the ladder (≈ 1 GPU-h): initialise the V-stream query to the mixer's query, and
    λ_1 = 0.
  * If that screen is positive or ambiguous, run a from-scratch ladder (≈ 40 GPU-h), because slot 32 showed that
    insertion fine-tunes miss learning-speed-type effects.
* **Kill line.** The insertion screen gives < 0.001 bits/token at k10 **and** the from-scratch ladder predicts
  < 0.003 at full scale.

### 4. Share only the KDA projections and gates across layer pairs; keep MLPs unique

* **Mechanism.** In ALBERT's ablation, sharing attention costs about half as much per removed parameter as sharing the
  FFN. At E = 768:
  * shared attention: 108 M → 83 M parameters, 82.3 → 81.6 average;
  * shared FFN: 108 M → 57 M, 82.3 → 79.5.

  Slot 08 tied *all* large matrices of layers l and l+8 (T2). An MLP-only tie (T2M) was proposed and not run. A
  KDA-only tie was never considered.
* **Arithmetic.**
  * KDA q/k/v/o plus gates are 919 KB per copy (slot 03). Tying them in pairs removes 459.5 KB per copy, i.e.
    0.92 MB of S. Break-even is +0.0197 bits/token.
  * Pro-rating T2's measured +0.0827 by parameters removed (1.18 M of 4.52 M) gives +0.0216, net ≈ +0.1 MB (worse).
  * With ALBERT's ×0.5 attention discount it is +0.011, net ≈ −0.4 MB.
  * T2's gap was still growing at e28 (+0.070 → +0.083).
* **Ceiling.** **0–0.4 MB, P(win) ≈ 25 %.**
* **Not a repeat.** T2 and T4 tied the MLPs too, and the MLPs are where Physics 3.3 and ALBERT agree sharing hurts
  most.
* **Cheapest first test.** Slot 33's ladder already has calibrated tie arms (aligned-average start). Add a KDA-only
  tie arm next to t2/u2 at k10 (≈ 1–3 GPU-h), using `tie08.py` with the tie list restricted.
* **Kill line.** The ladder-predicted full-scale ΔCE is > +0.016 bits/token (80 % of break-even).

### Stacking

* Ideas 1 and 3 are orthogonal: MLP bytes versus depth wiring.
* Idea 2 touches only the attention layers.
* Idea 4 frees bytes that idea 1 could spend.

At realistic values, 1 + 2 + 3 add up to ≈ 0.25–0.9 MB. Together with p2l2x20's −137 KB, that reaches the award only
if idea 1 lands near its top. All four need a from-scratch or long retrain of the chain to bank, and slot 04 shows a
better parent keeps only ~20 % after QAT. Ideas 1 and 4 change capacity, which QAT cannot recover, so they should
survive better than training-state gains (slot 28's r ≈ 1 assumption).

## (c) Attractive but failing here (one line each)

* **MoE at tiny scale** (Abnar; Krajewski; Clark; Physics 3.3). At fixed total parameters, dense is optimal below
  ~500 M; MoE stores 1.3× less per total parameter; the benefit is per FLOP. Wrong direction when bytes bind.
* **Product-key / memory layers** (Lample 2019; Berges 2024). Hundreds of thousands to millions of slots, matched on
  FLOPs, and the gain shrinks with tokens (MMLU +8.8 → +3.4 from 200 B to 1 T).
* **Engram, over-tokenised and SCONE n-gram tables, BLT hash n-grams, hash embeddings.** Billions of table entries;
  slot 08's 2.1 M hashed n-gram parameters gained nothing (+0.0015) on top of the PPMd prior and predecessor inputs;
  our token tables total 76 KB.
* **Byte-level hierarchies** (MegaByte, SpaceByte, BLT patches, H-Net, hourglass, MambaByte). Compute-matched with more
  parameters; slot 34 found coarser units worse here.
* **Swapping KDA for Mamba-2, RWKV-7, xLSTM or Gated DeltaNet.** KDA is the newest of the line and the 3:1 hybrid is at
  the published optimum; there is no parameter-matched evidence for any swap; a 150+ GPU-h chain.
* **Log-linear attention, Titans deep memory.** About 1 % ppl for O(log T)× or MLP-sized per-token CPU work in the
  recurrence.
* **DeltaProduct (n_h = 2).** At matched parameters −3 % ppl at 213 M but none when matched by heads; +0.7 engine-h per
  KDA layer must beat slot 25's 25–50 KB/h.
* **Relaxed recursive transformers / LoRA-relaxed sharing.** The gain is inherited from a bigger parent; slot 10: LoRA
  deltas are worth less than their bytes.
* **ALBERT/UT full sharing, MobileLLM block repeat, MoEUT.** Measured here (slots 08/10/25); the sharing gain shrinks
  with training; MoEUT's 44 M win (18.97 → 18.30 ppl) is at ~150 tokens/param.
* **DenseFormer, hyper-connections/mHC.** Dominated by AttnRes, which the leader has (1.767 / 1.747 vs 1.737).
* **Input-dependent AttnRes query.** −0.006 loss for d×d parameters per sublayer (≈ 1.2 M parameters here).
* **Differential attention.** Smallest test 830 M; the two-map split is awkward with 3 query heads and 1 KV head; MTA
  beats it at equal size.
* **Multi-token attention (key-query convs on logits).** The conv cousins on q/k/v (slot 32, Primer's MDHA) decayed as
  learning-speed effects; a 6×11 kernel over a 2048 window is costly on CPU.
* **FoX / PaTH positional gates.** FoX's gain shrinks with size and tokens; both touch only the 4 windowed layers,
  next to KDA that already forgets.
* **Memorizing Transformers.** Memory is within-document and KDA already spans the document; cross-document carry and
  kNN-into-transformer were negative here (slots 10/14), and SEMCACHE covers retrieval at the output.
* **SwiGLU / GLU variants.** −0.041 log-ppl vs ReLU at T5-base, but Primer finds ReLU² ≥ SwiGLU, Physics 3.3 finds no
  capacity difference at 1000 exposures, and ReLU²'s 80 % activation sparsity is what makes the CPU down-projection
  cheap.
* **Deep-thin reshaping** (MobileLLM; AttnRes's optimum moves deeper). Already very deep: d_model / L_b = 12, against
  AttnRes's optimum of 45 at 230 M.
* **"Raise memorisation capacity per bit"** (Morris; Physics 3.3; Kajitsuka; Nichani; Lu). Capacity is ~2–3.6 bits per
  parameter for every architecture at saturation, so the lever does not exist.

## (d) Open questions

1. **Does Frantar's sparsity gain stack with int4 QAT and an entropy-coded size term?** Two sub-questions:
   * Are today's 26 % QAT zeros already "using" part of it? That decides between the 7 % and the 18 % end of idea 1.
   * Panferov says capacity factors multiply; Harma says errors compound when the steps are sequential. No paper
     trains sparse + int4 + rate jointly.
2. **Which architecture gains survive 37 k tokens/param of in-sample training?**
   * Evidence that the gain persists or grows: sparsity (Frantar), ReLU² (Primer 1.71× → 1.90×), BLT hash
     n-grams, H-Net, selective attention at ~2 k tokens/param.
   * Evidence that it shrinks: sharing (MobileLLM), memory layers, FoX, q/k/v convs (slot 32).

   No paper trains a small LM past ~8 k tokens/param (RWKV-7 0.1B).
3. **How much of the transformer's gain over PPMd is in-context (attention/KDA exploiting the document) versus
   parametric (rules in the weights)?** A cheap CPU ablation would answer which family (attention scoring vs MLP
   capacity) has more headroom: score with KDA state reset per sentence, or with the attention window cut to 64.
4. **Is an n:m int4 kernel at 2× width time-neutral on Zen 3?** This gates idea 1. The engine already skips zero
   activations in MLP-down (19.6 % density). Weight sparsity in MLP-up is the new part.
5. **Does selective attention's KV pruning compose with SEMCACHE?** SEMCACHE keys come from last-layer states, which
   pruning might change.
