# Slot 39 — literature search: closing the low-bit gap, neural compressors that pay for their weights, the chain

_2026-11-24. This note is reading and reasoning only: no compute was used. Literature was read on 2026-11-24, from arXiv
abstracts and HTML versions; where only an abstract was available, that is stated. Local facts come from
docs/notes/04, 24, 28, 33, 35, 37b, docs/landscape.md and board/log.md._

**Exchange rate used throughout.** K = 0.765 × 487,298,491 / 8 = 46.6 MB of S per bit/token, so 0.01 bits/token is
0.466 MB. One container byte costs 2 bytes of S. The award needs −934 KB against cmix-neif 2.0, which is −797 KB
beyond p2l2x20.

## 0. Answer first

* **The literature has no single lever with good evidence for −0.8 MB on this setup.** The gains reported for QAT
  methods newer than ParetoQ come from three places, and none of them applies here:
  * QAT runs that are short of training (our QAT is saturated: 20 and 40 epochs tie at matched bytes);
  * activation outliers (our int8 activations cost nothing: +0.003 bits/token when they are removed);
  * the regime at 2 bits and below (we are at 3.0 bits/weight after entropy coding).
* **The 0.069 bits/token gap looks like the price of the bits, not a training failure.** With slot 28's elasticity
  β = 0.12–0.20 bits/token per e-fold of parameters, the gap equals an effective-parameter factor of
  exp(−0.069/β) = 0.56–0.71 at 3.0 stored bits/weight. QuEST's fitted factors (W+A, Llama-type models of 30–800 M
  parameters) are 0.70 at 4 bits and 0.43 at 3 bits; LSQ's are 0.56 and 0.32 [QuEST, Table 2]. Per stored bit, the
  leader's quantiser (a 4-bit grid with a size term and entropy coding) is already at or past the best published
  frontier.
  * Caveat: the comparison mixes weight+activation numbers with our weight-only case, and β is uncertain.
  * Overtraining makes the gap larger [Kumar et al. 2024; Ouyang et al. 2024]. Our model has seen
    ≈ 37,000 tokens per parameter, so a large gap is expected.
* **Hard upper bound for changing the quantiser's form** (codebooks, lattices, TCQ, relative-entropy coding).
  * An entropy-coded scalar quantiser at high rate is 0.5·log2(πe/6) = 0.254 bits/weight above the Shannon bound.
  * Over 9.29 M weights and two copies, that is ≈ 0.59 MB of S at equal distortion. That is the ceiling of the whole
    family, before any co-adaptation loss.
  * At ~3 bits the gap is smaller. Slots 23 and 35 measured well under this ceiling.
* **What is left are cheap tests of 0.1–0.3 MB each.** Together with p2l2x20 (−137 KB) and the in-limit subset of
  ex-girlfriend 2.0 (≈ −110 KB, note 37b), the award needs nearly every ceiling below to come true at once.

## (a) Shortlist (ranked by expected value per GPU-hour)

### 1. Audit and replicate upstream's final low-LR stage, with oscillation control

* **Mechanism.** Upstream's chain ends with a 16-epoch stage at lr 1e-7 to 1e-15 (`chain/07_fp32.json`) after QAT.
  Its eval moved from **1.40948 (QAT e96) to 1.40507** (`chain/results/qat.json`, `fp32.json`), a change of −0.0044.
  * Our arms replaced this stage with a strict eval. Slot 04 found that QAT-phase and strict evals differ by only
    0.00027 on our ctl arm, using upstream's own trainer rx7r. So the −0.0044 is most likely a real change in the
    model, and p2l2x20 does not have it.
  * The literature mechanism: in QAT, weights oscillate across rounding thresholds near the end of training. Taking
    the last iterate picks an arbitrary point in that oscillation. Two published fixes are iterative freezing and
    dampening [Nagel et al. 2022]. An annealed low-LR stage, or EMA of the latent weights, has the same effect.
  * Nagel's large effect ran through BatchNorm statistics, which we do not have. So expect the small,
    transformer-sized share of it.
* **Ceiling.** 0.0044 × 46.6 MB = **≈ 0.21 MB**. Up to ≈ 0.3 MB if freezing also lets QAT continue usefully.
* **Not a repeat.** "Longer QAT" (l2x40) continued at the QAT learning rate. This is the separate end stage at
  ~1e-7, which we never ran on any arm.
* **Cheapest first test.**
  * (i) CPU, minutes: count codes that differ between p2l2x20's milestones e19 and e20 (`train/milestones/`). Many
    flips are the oscillation signature.
  * (ii) GPU: run upstream's `07_fp32.json` on p2l2x20 for 2 epochs (3.67 GPU-h/epoch on A100, plus a 1.4 GPU-h
    strict eval, ≈ 9 GPU-h). Re-export, and score with the proxy at the real NP2 bytes.
* **Kill line.** Strict CE improves by < 0.0005 bits/token after 2 epochs, at equal or smaller container.

### 2. QAT in the "compensation" regime: peak learning rate and λ schedule

* **Mechanism.** Our QAT, like upstream 2.0's, re-warms to the full bf16 peak LR of 5e-4. Its endpoint does not depend
  on the parent:
  * upstream's uncooled parent (1.3774) and a cooled one (1.345) end at the same place;
  * parent2 kept only ~20 % of its bf16 gain (slot 04).

  That is the signature of a QAT that re-learns instead of compensating.

  ParetoQ reports a learning transition. At ≥ 3 bits, QAT should stay close to the pretrained model, and it uses QAT
  learning rates well below pretraining (2e-5 for LLMs) [ParetoQ §3–5]. StableQAT's tables show that the 4-bit and
  3-bit results swing by several points with QAT learning rate and budget [StableQAT, Table 1].

  A second, untested knob is a schedule on λ, the size-term weight: strong early, weaker late, or the reverse. All our
  arms used a constant λ. Beehive's one schedule comparison was −590 KB in its favour.
* **Evidence against** (it is substantial):
  * neif 1.0 used a low QAT peak (6.25e-5). Beehive switched to 5e-4 and gained, though as part of a bundle.
  * The capacity arithmetic in §0 says the endpoint may simply be capacity-bound.
  * Restarting from the shipped point at full LR lost; nobody has tried a low LR from a bf16 parent.
* **Ceiling.** If a low LR keeps 15 % of the 0.069 gap, that is 0.010 bits/token ≈ **0.48 MB**. This is optimistic.
  A realistic figure is 0–0.2 MB.
* **Not a repeat.** Slot 04 swept λ, length, parent and restart-from-shipped, all at peak LR 5e-4. Nobody has swept
  the QAT peak LR or the λ schedule.
* **Cheapest first test.** Two 5-epoch arms from parent2, plus a 5-epoch parent2 control at 5e-4:
  * lr 1e-4;
  * lr 5e-4 with a λ ramp.

  Each costs ≈ 5.5 GPU-h, ≈ 17 GPU-h in all. Compare on the S proxy with the real NP2 export, because a low LR also
  moves bytes more slowly. Only a winner gets a 20-epoch confirmation (≈ 20 GPU-h).
* **Kill line.** No 5-epoch arm beats the control by ≥ 0.003 bits/token-equivalent on the proxy (≈ 140 KB); or the
  20-epoch confirmation is < 0.002 better than p2l2x20 at matched bytes.

### 3. Replace the straight-through estimator: trust masking, a smooth surrogate, PV-style code moves, rate-aware rounding

* **Mechanism.** The leader's QAT uses LSQ/STE-style gradients through round(). Four families claim better low-bit
  endpoints:
  * QuEST masks the gradient of weights whose quantisation error is large (clipped weights; 7.9 % of p2l2x20's weights
    sit at ±7) [QuEST].
  * StableQAT uses a bounded Fourier-series surrogate of the rounding gradient [StableQAT].
  * PV-Tuning alternates continuous updates (scales) with discrete code moves on the τ weights with the largest
    update, using the end-to-end loss [PV-Tuning].
  * Entropy-constrained assignment rounds each weight in the forward pass to the level that minimises
    distance + λ·bits. The leader instead puts the rate only in the loss [ECQ, Becking et al.].
* **Evidence.**
  * QuEST vs LSQ at W4A4: loss 3.272 vs 3.315 (30 M parameters) and 3.135 vs 3.240 (50 M), with effective-parameter
    factors 0.70 vs 0.56 at 4 bits. But the training is short (100 tokens/parameter) and includes activations.
  * StableQAT vs ParetoQ (Llama-3.2-1B, weight-only) gains +6.3 points at 3 bits with 10 B tokens, but only +0.3 to
    +0.6 when QAT gets 20 B tokens. **The gain shrinks fast as the QAT budget grows, and ours is saturated.**
  * PV-Tuning vs STE: wiki2 perplexity 8.79 → 8.43 (scalar GPTQ, 2.14 bits) and 6.41 → 5.90 (AQLM, 2.01 bits)
    on Llama-2-7B. All results are at ≤ 2.5 bits; the abstract and tables give no 3–4-bit numbers.
  * DiffQ's pseudo-noise is only "competitive with STE" (abstract).
* **Ceiling.**
  * Optimistic transfer of QuEST's 0.56 → 0.70 factor: ln(0.70/0.56) = 0.22 e-folds × β 0.15 = 0.033 bits/token
    ≈ 1.5 MB. Not credible here: activations, short training.
  * Realistic: 10 % of the gap, 0.0069 bits/token ≈ **0.32 MB**.
* **Not a repeat.** GPTQ re-rounding (slot 35) was one-shot and layer-wise on co-adapted weights, and it lost through
  co-adaptation. PV's code moves are small, gradient-chosen, and interleaved with continued training. Nothing in
  slot 04 changed the gradient estimator or the rounding rule.
* **Cheapest first test.** Three 5-epoch arms from parent2 that share §2's control: trust-mask, Fourier surrogate, and
  ECQ rounding (≈ 16 GPU-h). Then a PV-style finish on p2l2x20: 1 epoch of discrete moves with the λ-aware criterion,
  scales trained (≈ 2 GPU-h).
* **Kill line.** As in §2. An effect that only speeds up convergence will appear at 5 epochs and vanish by 20, so a
  20-epoch confirmation at matched bytes (≥ 0.002 bits/token) is required before any claim.

### 4. SEMCACHE in compressed memory: bring ex-girlfriend 2.0's out-of-limit gain inside 10 GiB

* **Mechanism.** SEMCACHE is a kNN-LM over last-layer transformer states:
  * a ring of 2^24 entries;
  * 64-byte SimHash/4-bit keys;
  * 2.2 GB of RAM.

  Ex-girlfriend 2.0 got −378 KB more payload by spending 3 × 6.16 GiB and ≈ 95 h. The kNN-LM literature compresses
  such datastores with little loss [He, Neubig & Berg-Kirkpatrick 2021]:
  * PCA / product-quantised keys;
  * pruning of redundant entries;
  * adaptive retrieval only where the LM is unsure (up to 6× faster at comparable perplexity).

  Applied here:
  * 16–32-byte PQ keys would fit the 2^25 ring and a second (layer-12-keyed) instance in roughly the RAM of today's
    single instance;
  * pruning entries the cache never retrieves would buy probes.
* **Ceiling.** EG2's total −378 KB minus the in-limit subset 37b estimates (−60 to −200 KB) leaves **≈ 0.18–0.32 MB**.
  Run time (EG2's geometry costs tens of hours) is the binding constraint, not RAM alone.
* **Not a repeat.** Slot 16 resized the index and ring by ±1 GiB at the release geometry and key. No compressed-key
  or pruned datastore was tried. **Do not duplicate 37b**: it covers what of EG2 fits as is; this is the compression
  step after it.
* **Cheapest first test.** CPU replay of the cache on a dumped 50 MB slice of last-layer states (the method of
  landscape §7.2 #5): exact 64-byte keys vs PQ-32 / PQ-16, and 2^24 vs 2^25 entries at equal bytes. Measure bits
  saved per GiB and per hour. CPU only, ≈ 20–40 core-h.
* **Kill line.** At ≤ 10 GiB total and ≤ +3 h, the replay gain over the release cache extrapolates to < 100 KB of S.

### Cost and stacking

Items 1–3 share one control and one export path: about 45 GPU-h for every first test, and 9 GPU-h for item 1 alone.
Item 4 is CPU only.

If everything lands at its realistic value, the stack beyond p2l2x20 is roughly:

| item | KB of S |
|---|---:|
| 37b's in-limit subset | −110 |
| item 1 | −150 |
| item 2 | −100 |
| item 3 | −150 |
| item 4 | −150 |
| slot 25's free-headroom loop | −100 |
| **total** | **≈ −760** |

That is just short of the −797 KB still needed. Each term is a ceiling at its own kill line, and the terms are not
known to add.

## (b) Looked at and rejected

| idea (sources) | why not here |
|---|---|
| Ternary / 2-bit with more parameters, from scratch (BitNet b1.58; Spectra/TriLM 2407.12327; BitNet Reloaded 2407.09527; ParetoQ 2502.02631) | Spectra: ternary beats float and quantised models at equal bits only **above 1 B** parameters. Small ternary models need ~2× hidden size. QuEST's factors per bit are best at 4 bits (0.70/4 vs 0.16/2). Our λ curve is convex: 3.43 → 2.80 bits/weight cost +0.024 bits/token, and it steepens below. 2× parameters also doubles matmul time (> 5.3 h of headroom). In-sample and 37 k tokens/parameter make low bits worse [Kumar 2411.04330; Ouyang 2411.17691] |
| Hadamard / rotation QAT (QuaRot, SpinQuant, QuEST's HT, RoSTE) | Mainly fixes activation outliers, and our activations cost nothing. For entropy-coded weights, Gaussianising raises entropy at fixed MSE (the Gaussian has maximal entropy). QAT with a size term already moves along flat gauge directions; slot 35 bounds the gauge at ≤ 27.7 KB |
| Variational / bits-back / relative-entropy weight coding (MIRACLE 1810.00440, Bayesian Bits) | Whole-family ceiling ≤ 0.59 MB (space-filling bound, §0). Slot 35's soft-coding ceiling is 55–343 KB before overhead. Sampled weights are off-grid, which needs int8 weight kernels (time) |
| DiffQ / NIPQ pseudo-noise with learned bits per group (2104.09987) | "Competitive with STE" only. Learned bit allocation equals the per-row Fisher/step allocation already tried (sgn arms +588 / +1,644 KB) |
| Per-layer mixed precision, per-tensor λ | One λ is the rate-distortion equal-slope optimum when the rate estimate is right. Fisher row allocation exists; trained row steps lost |
| Outlier side lists (SpQR, SqueezeLLM, OWQ) | The unified capacity law finds 0 % outliers Pareto-optimal [Panferov 2506.01863]. The ±15 grid lost ~1.7 MB at matched λ (slot 04) |
| Low-rank high-precision branch (SVDQuant, LQER, pQuant 2602.22592) | An int8 parameter costs 16 bits of S and must earn ≈ 21 bits of transformer code (bf16: ≈ 42); the marginal int4 parameter earns ≈ 8 (slot 28) |
| Trellis / lattice QAT (QTIP; E8-QAT 2610.27699; LC-QAT 2606.10531) | Retired family (slot 23: D4 QAT −550 KB). Recent work targets 2 bits. Same ≤ 0.59 MB bound |
| Quantisation-aware distillation (BitDistiller et al.) | Slot 26: no realistic arm helps in-sample |
| Compute-optimal QAT fraction; cooldown fused with QAT (2509.22935) | Already the recipe (QAT as cool-down, moments carried). Our length test is saturated |
| Quantisation-friendly pretraining (kurtosis regularisation, OSP) | The QAT endpoint does not depend on the parent (an uncooled parent ended equal) |
| Dynamic evaluation (Krause 2018; Rannen-Triki 2403.01518) | Gains need distribution shift; in-sample has none. Slot 07: ≤ 15 KB/h |
| Prequential / online-only (NNCP: enwik9 107,261,318 B; Blier & Ollivier 2018) | The CPU cannot train in 50 h. Slot 12 tier 3: −0.7 to −2.0 MB |
| Optimal size with weights counted (Delétang 2309.10668; Heurtel-Depeiges 2410.05078; L3TC 2412.16642) | They agree small (M-parameter) models win when counted, but use fp16 weights (gzip saves ~10 %). We are at 3.0 bits/weight and at the measured optimum (slot 28) |
| Weight sharing / recursive transformers, hypernetworks | Slots 08/10 (tie −1.06 MB; LoRA deltas worth less than their bytes). Weights are i.i.d. (fx2 order-1: 3.7858 vs 3.7860 bits) |
| In-context retrieval augmentation (RETRO, In-Context RALM) | Slots 10/14 (cross-document context and kNN features: negative or worse in shippable form). Gains are reported on held-out data |
| LUT low-bit CPU kernels (T-MAC, bitnet.cpp) to free time | Freed time has no buyer above ~50 KB/h, and 5.3 h are already unspent. Beehive found nibble-packed weights neutral or slower |
| Multi-token prediction | Slot 37 |

## (c) The chain: what produced each jump, and what still yields

Rows from docs/landscape.md §4.1–4.3; computed splits marked.

| step | ΔS | what produced it |
|---|---:|---|
| fx2-cmix → cmix-lex | −1.14 MB | dictionary and CM work (pre-transformer) |
| cmix-lex → fx2-cmix-T | −9.2 MB (8.4 %) | an offline-pretrained 6 M int4 transformer in place of the online LSTM (0.911 vs 1.23 nats/byte); 2.93 MB container |
| fx2-cmix-T → neif 1.0 | −4.51 MB (4.5 %) | <ul><li>16 layers / 7.8 M, window 2048 (−49 KB vs 1024), ~1,000 bf16 epochs over four stream forms</li><li>**fed rows**: losing title rows costs 0.8–0.9 MB; link context ≈ 180 KB (slot 10)</li><li>page form and metadata block (−17.5 MB of stream, time)</li><li>BITLSTM ≈ −0.3 MB</li><li>CM tuning −26 to −52 KB each, dictionary −106 KB, order −100 KB, bf16 container −115 KB/copy, stub −101 KB</li></ul> |
| neif 1.0 → beehive | −1.21 MB (1.26 %) | <ul><li>**size term over all 64 QAT epochs: −590 KB by its own proxy**</li><li>the rest, ≈ −0.62 MB (computed): new block (one KV head, value embeddings, d_mlp 1024, prior-logit head, attention residuals), **trained from scratch for 930 epochs**, plus 3 CM settings, never split</li></ul> |
| beehive → neif 2.0 | −1.32 MB (1.39 %) | <ul><li>**SEMCACHE −730 KB**</li><li>census transform −111 to −273 KB</li><li>frozen BITLSTM sets −109 KB</li><li>fast-weight head −71 KB</li><li>container coding −43 KB, forecasts −23 KB, packer −19 KB, floor −5.5 KB</li><li>program +47 KB</li><li>transformer retrained on the new stream from beehive's dequantised container: container +95 KB/copy, CE effect never isolated</li></ul> |
| neif 2.0 → ex-girlfriend 2.0 | −0.35 MB | SEMCACHE geometry plus 2 more instances, fast-weight head on 12 blocks, no BITLSTM reset; **out of limits** (24.3 GiB, ≈ 95 h). Details: docs/notes/37b-exgirlfriend2.md |
| other forks | cmix-views −248 KB of archive (14 GiB, 58 h, out of limits); cmix-wolf −28 KB; neif 3.1 not a result (weights +1.0 bits/token, measured) | |

**Levers the chain shows still yielding:**

1. **Retrieval over transformer states (SEMCACHE)**: −730 KB on introduction, then −378 KB more when given 3× the RAM
   and ~2× the time. It is the only lever whose second application was still large. It is limited by RAM and time,
   not by idea. We have not touched it: p2l2x20 runs the release cache. → item 4, and 37b for the in-limit part.
2. **The size term**: −590 KB (beehive), then −137 KB (our λ×2). Diminishing; it sits at its optimum (slots 04, 24).
3. **Architecture plus from-scratch training**: beehive's ≈ −0.62 MB residual (computed) was never split between
   block and training, and has not been repeated since. 2.0 was warm-started from a dequantised int4 container.
   * Slot 32 found block changes to be learning-speed effects.
   * Slot 04 found that parent gains survive QAT at ~20 %.

   So this lever is likely exhausted for us, unless item 2 changes how much of a parent survives QAT.
4. **Fed rows and stream transforms**: large in 1.0 (prompt rows) and 2.0 (census). Mined since by slots 09, 10, 14
   and 27.
5. **CPU-stack tuning**: tens of KB per item, and flat (slot 36).

**Pointers, not duplicated here.** The ex-girlfriend 2.0 / neif 3.1 dissection is in
docs/notes/37b-exgirlfriend2.md: what fits the limits on top of p2l2x20 is ≈ −60 to −200 KB. Neif 3.1's two
memory-leak fixes are output-neutral.

## Sources

* ParetoQ — Liu et al. 2025, <https://arxiv.org/abs/2502.02631> (HTML v2 read).
* QuEST — Panferov et al. 2025, <https://arxiv.org/abs/2502.05003> (HTML v2: Tables 1–3).
* Unified scaling laws for compressed representations — Panferov et al. 2025, <https://arxiv.org/abs/2506.01863>.
* Scaling laws for precision — Kumar et al. 2024, <https://arxiv.org/abs/2411.04330>.
* Low-bit quantization favors undertrained LLMs — Ouyang et al. 2024, <https://arxiv.org/abs/2411.17691>.
* Compute-optimal QAT — Dremov et al. 2025, <https://arxiv.org/abs/2509.22935> (abstract only).
* StableQAT — 2026, <https://arxiv.org/abs/2601.19320> (HTML v2: Table 1).
* PV-Tuning — Malinovskii et al. 2024, <https://arxiv.org/abs/2405.14852>.
* Overcoming oscillations in QAT — Nagel et al. 2022, <https://arxiv.org/abs/2203.11086> (abstract only).
* DiffQ — Défossez et al. 2021, <https://arxiv.org/abs/2104.09987> (abstract only).
* MIRACLE — Havasi et al. 2019, <https://arxiv.org/abs/1810.00440>.
* Spectra/TriLM — <https://arxiv.org/abs/2407.12327>.
* BitNet b1.58 Reloaded — <https://arxiv.org/abs/2407.09527>.
* pQuant — <https://arxiv.org/abs/2602.22592>.
* E8-QAT — <https://arxiv.org/abs/2610.27699>.
* LC-QAT — <https://arxiv.org/abs/2606.10531>.
* Physics of LMs 3.3 (2 bits/parameter, int8 keeps it) — <https://arxiv.org/abs/2404.05405>.
* Revisiting dynamic evaluation — <https://arxiv.org/abs/2403.01518>.
* Compression via pre-trained transformers — <https://arxiv.org/abs/2410.05078>.
* L3TC — <https://arxiv.org/abs/2412.16642>.
* NNCP — <https://bellard.org/nncp/>.
* Efficient Nearest Neighbor Language Models — He, Neubig & Berg-Kirkpatrick 2021, EMNLP (cited from memory, not
  re-fetched).
* ECQ (entropy-constrained QAT) — Becking et al. 2022 (cited from memory).
* Upstream chain files: `$HP_WORK/upstream/cmix-neif-2.0/training/tf/3_train/chain/{06_qat,07_fp32}.json` and
  `results/{qat,fp32}.json`.
