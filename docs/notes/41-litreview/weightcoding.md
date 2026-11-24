# Slot 41 lit review — weightcoding: describing paid-for weights in few bits (MDL, two-part vs prequential)

_2026-11-24. Reading and arithmetic only; no compute. 59 papers/sources in `weightcoding.tsv`: 34 full, 18 partial,
7 abstract (ECQ and MIRACLE were consulted, not counted). Four clusters: (A) entropy-coded / RD-optimised
quantisation, pruning, context coding; (B) variational, bits-back, relative-entropy coding; (C) MDL, prequential
codes, memorisation capacity, online neural compressors; (D) shared, structured, sparse and generated weights._

**Exchange rates used.** K = 46.6 MB of S per bit/token (0.01 bits/token = 0.466 MB). One container byte = 2 B of S.
1 bit/weight over 9.24 M weights = 1.155 MB per copy = **2.31 MB of S**. The weights of p2l2x20 cost
2 × 3,483,102 B = 6.97 MB of S = **0.150 bits/token-equivalent** (6.97 / 46.6).

## Answer to the key question

**No.** The literature has no representation of a 6–9 M-parameter transformer that costs materially fewer than ~3.2
bits/weight at the same loss in our regime. It also has no way to avoid paying for the weights twice under a 50 h
single-core budget. Each family's ceiling is set by a bound that is already partly measured locally:

| family | best-case saving | source of the bound |
|---|---:|---|
| better quantiser form (trellis/DQ, lattices, REC/variational, transforms) | ≤ 0.254 b/w ⇒ **≤ 0.59 MB**, one shared pool, not additive | space-filling gap of ECSQ vs R(D) at high rate (Gaussian test channel); Choi 1612.01543 and Neural Weight Compression 2510.11234 find ECSQ at or near the practical optimum once values are retrained |
| bits-back on near-tie int4 choices | 55–343 KB | slot 35 ceiling (K-FAC); Hinton & van Camp §7 gives the mechanism |
| context modelling of codes | ≤ 67 KB (oracle per-row table) | slot 03; DeepCABAC/NNC contexts are what we already have |
| sharing / hashing / TT / Kronecker / Monarch / BTT / hypernets / seeds | ≈ 0 per stored parameter on LMs | Qiu 2406.06248 (BTT ≈ dense on GPT-2 once the LM head is excluded; parameter-sharing structures scale worse); slots 10 and 25 |
| sparse + quantised (more width at equal stored bits) | optimistic 0.25–0.65 MB, realistic ≤ 0.2 | Frantar 2309.08520 multipliers minus mask cost; Kuzmin 2307.02973: quantisation beats pruning on transformers |
| prequential / online (no shipped weights) | **negative by ≥ 9 MB** | arithmetic below |

**Capacity cross-check.** GPT-style models of 0.1–20 M parameters store α = 3.51 bits/param of random data in bf16
and 3.83 bits in fp32 [Morris 2505.24832, Table 1]. For a 6.86 M model that is 2.5·10^7 bits. Our container stores
3.0–3.2 bits per parameter, already close to what the parameters can hold, so a different representation of the
*same* parameters can win at most a few tenths of a bit per parameter. Voita & Titov 2003.12298 point the same way:
on pure memorisation (control tasks), the paid-weight variational code is **9–15 % shorter** than the online code.
On the generalisable task the two are equal.

### Prequential instead of shipping weights: the arithmetic

* **Compute.** The C++ engine does 487 M rows of inference in ≈ 26 h, i.e. 18.7 M rows/h. A training step costs
  ≈ 3× a forward pass, so an ideal one-core trainer would do ≤ 6 M rows/h. Slot 12 measured 1.5–2.8 M rows/h. **One
  single pass of online training of today's model would take 80–325 core-hours**, against 50 h that must also hold
  the CM (~24 h). A prequential transformer therefore has to be ≥ 4–10× cheaper per token, i.e. a ~1 M-parameter
  class model, and it sees each token once.
* **What online neural codes achieve on enwik9 itself** (LTCB):
  * nncp v3.2, an online transformer on an RTX 3090 for ~67 h: 106.63 MB.
  * jax-compress (TPU, 31 h): 113.4 MB.
  * cmix-lex (online LSTM + CM, one core, 40 h): 109.19 MB.

  The leader, paying 7.5 MB for weights, is at 93.39 MB. The in-domain step cmix-lex → fx2-cmix-T, which replaced an
  online LSTM with a pretrained 6 M transformer, was **−9.2 MB**. To pay off, a prequential code would have to land
  within 0.150 bits/token of the memorised model. With a GPU it is still ≥ 13 MB (0.28 bits/token-equivalent) behind.
* **Theory says why.** A prequential code only captures structure that generalises from the prefix to the next
  block [Blier & Ollivier 1802.07044]. Memorised, random-like content gives an excess description length of ≈ 0
  [Donoway et al. 2601.04728]. The leader's advantage comes from 700 epochs of in-sample memorisation, which only a
  two-part code can sell.
* **Hybrids are already measured or unaffordable.**
  * Decoder-side adaptation: dynamic evaluation ≤ 15 KB/h (slot 07).
  * Ship a cheaper W0 and fine-tune it in comp9: ≤ 52 % recovery of the damage, 89 % needed (slot 12).
  * Prequential with replay streams [Bornschein 2210.07931] is the best online method per unit of compute, but each
    replay stream adds one forward and one backward pass per token.

  Paying once instead of twice needs comp9 to derive W from enwik9. That is GPU-scale training: dead.

## (a) Map of the sub-field

Coding of paid-for weights splits into five lines:

1. **Two-part codes with quantisation and entropy coding.** Deep Compression; Hessian-weighted ECSQ; DeepCABAC and
   the MPEG NNC/NNR standard with dependent (trellis) quantisation; ECQ and entropy-penalised training. Most results
   are reported against fp32 or uncoded baselines that we passed long ago. Where a rate-aware, retrained scalar
   quantiser is the baseline, the residual gains are ≤ 6–8 % (DeepCABAC RD assignment, DQ in PTQ) or vanish (Choi).
2. **Variational / bits-back codes and relative-entropy coding (REC).** Hinton & van Camp; Bayesian compression;
   MIRACLE; A* coding; GPRS; COMBINER/RECOMBINER. These are theoretically optimal, but:
   * per-block overheads are log2(KL+1) + O(1), which is 40–50 % of KL at 16–20-bit blocks and ≈ 2 % at 48 bits;
   * in the regime closest to ours (over-fitted INRs whose weights are paid for) they reach only *parity* with
     quantise + entropy coding (RECOMBINER vs VC-INR);
   * the large reported compression ratios come from pruning whole units.
3. **MDL accounting.** Blier & Ollivier, Voita & Titov, Bornschein, the 2026 EDL and PAC-MDL papers. Prequential codes
   win when data are scarce relative to parameters; paid-weight codes win on memorisation.
4. **Parameter-efficient representations.** HashedNets, TT, Monarch, BTT, PRANC/NOLA, SeedLM, hypernetworks, NeRN,
   SLTrain. These trade FLOPs or held-out regularisation for parameters. None shows > 1 dense-parameter-equivalent per
   stored parameter for a language model at equal FLOPs.
5. **Sparse-vs-quantised scaling laws.** Frantar ×2, Kuzmin. Sparsity is worth something only at very long
   training, and only if the mask is cheap.

## (b) Top ideas for our setting (all small; ranked by value per GPU-hour)

Ideas 1, 3 and 5 draw on **one shared pool**, the ≤ 0.59 MB space-filling gap. Do at most one of them beyond its
first test.

### 1. Entropy-coded dependent quantisation (8-state trellis, as in NNC) inside QAT

* **Mechanism.** Two interleaved scalar quantisers (even and odd multiples of Δ) with a state machine, and
  per-state entropy contexts. Our λ·bits term empties the odd levels, giving an effective step-2 grid
  {0, ±2, ±4, ±7} for 83 % of the weights. DQ is the standard way to get step-1 reconstruction density at a step-2
  rate. Decoding is a trivial state machine: no kernel change, no run-time cost.
* **Evidence.**
  * Haase et al. ICIP 2020 (abstract): −5.78 % bit-rate vs NNC uniform + CABAC at −0.37 % accuracy (PTQ).
  * DeepCABAC: RD-aware assignment −7.5…−8 % in PTQ.
  * Against: BCJR-QAT 2605.10655, where trellis *QAT* came out worse than trellis PTQ.
  * Against, and closest to home: slot 23's D4 QAT (+550 KB), where parity coupling refilled the odd levels.
* **Ceiling.** 5.8 % × 3.2 b = 0.186 b/w × 2.31 = **0.43 MB** before co-adaptation loss. Realistic ≤ 0.1–0.2 MB.
* **Not a repeat.** Slot 23 tested fixed-rate lattices (E8/D4) and QTIP-style codes. DQ is variable-rate, with
  state-dependent entropy contexts.
* **Cheapest test.** CPU / PTQ: quantise the bf16 parent2 with 8-state DQ and with ECSQ at matched coded bytes.
  Compare strict CE on a 1–5 M-token slice (≈ 0.5 GPU-h of evaluation). Only if DQ wins, run a 1 GPU-h ladder QAT
  with STE through the Viterbi assignment.
* **Kill line.** In PTQ, DQ < 0.003 bits/token better at equal bytes. In ladder QAT, < 100 KB of S at equal CE.
  Also kill if odd-level occupancy refills the way D4's did, with no rate gain.

### 2. Free-energy (bits-back) coding of near-tie int4 codes, with fixed-length discrete REC blocks

* **Mechanism** [Hinton & van Camp 1993 §7].
  * Per weight, take a cost vector c_k = −log2 p(k) + ΔL_k (full-data gradient + K-FAC). Draw the code from
    r_k ∝ 2^(−c_k) instead of taking argmin c_k. The cost becomes the free energy, saving up to log2(#near-ties).
  * Code it with discrete ordered-random coding in fixed-length 20–48-bit blocks, applied only to weights with
    H(r) > 0.1 bit. The overhead is ≈ 1 bit per 20-bit block, i.e. 2–5 % of those weights' KL
    [A* coding 2201.12857; space partitioning 2405.12203].
  * Both copies shrink, the kernels stay int4, and the decoder regenerates the codes from a PRNG in under a second.
* **Ceiling.** Slot 35's 55–343 KB of S minus ~5 % overhead. Realistic ≤ 0.15 MB.
* **Not a repeat.** Slot 35 retired soft coding as *unmeasurable*. The papers supply a concrete block coder with
  known overhead, and the flip test below makes it measurable.
* **Cheapest test.** 2–4 GPU-h: the full-data gradient/K-FAC pass slot 35 proposed, then sample codes from r on
  p2l2x20 and measure the real ΔCE against the predicted E_r[ΔL].
* **Kill line.** Measured flip cost > 2× predicted, or net saving < 60 KB of S.

### 3. Sparse-and-wide MLPs at equal stored bits (learned mask, or a seeded random support costing 0 index bits)

* **Mechanism.** With N nonzeros trained from scratch at very long training, a sparse model matches a dense one of
  1.59 N (50 %), 2.16 N (75 %) or 2.63 N (87.5 %) [Frantar 2309.08520]. Sparsity is favoured beyond ~3–70× Chinchilla,
  and we are at ~37k tokens/param.
  * **Learned mask:** the entropy of the mask is 3.24 b per nonzero at 75 % sparsity and 4.35 b at 87.5 %. That
    leaves +7 % / +11 % effective parameters per stored bit (0.335 / 0.348 vs 0.3125 dense).
  * **Seeded random support** [SLTrain 2406.02214; Liu 2202.02643]: the mask is free, but random support is worse
    than learned support, and "with small networks random pruning hardly matches even at mild sparsity" (Liu).
  * Our QAT's 26 % zeros are already a learned, entropy-coded sparsity, so the marginal lever is *more width at
    higher sparsity*.
* **Ceiling.** Learned mask on the MLPs (67 % of bytes): 0.048–0.073 e-folds × β 0.12–0.20 = 0.006–0.015 bits/token
  ⇒ **0.25–0.65 MB** (optimistic). If a random-support nonzero were worth 1.2 dense parameters at no mask cost:
  0.15 × ln 1.2 × 46.6 = 1.27 MB. There is no evidence for that at our size, and Liu's small-network result points
  against it. Realistic ≤ 0.2 MB, after the int4 interaction and the slower unstructured-sparse kernels.
* **Not a repeat.** Slot 28 widened *dense* models (more bytes). Slot 03 pruned post hoc. Nobody has trained
  sparse-wide against dense-narrow at equal nonzeros.
* **Cheapest test.**
  1. CPU, hours: time an int4 random-support / CSR matvec in the engine against the dense `vpmaddubsw` path, per
     nonzero. The engine already has sparse nibble kernels for mlp.down and the prior.
  2. Only if (1) passes: ladder from scratch (≈ 40 GPU-h). d_mlp 2048 at 50 % sparsity (seeded and learned) vs dense
     1024, equal nonzeros, both with QAT and real coding.
* **Kill line.** CPU cost > 1.5× dense per nonzero, or the ladder arm < 0.003 bits/token better at equal coded bytes.

### 4. Transform-coding gain audit (KLT/ELT per matrix), CPU minutes

* **Mechanism.** Net gain per weight = 0.5·log2 G − ~0.10 b/w − basis cost, where G = arithmetic/geometric mean ratio
  of the row/column covariance eigenvalues (plain and Fisher-weighted). The 0.10 b/w is the Gaussianisation penalty
  for Laplacian-like weights; the basis costs 0.6–0.75 b/w if it is stored per 192-wide matrix.
* **Evidence.** Young et al. 2009.01174 claim ~1 b/w, but against fixed-length codes, and KLT = ELT after retraining.
  Oktay 1906.06624's gain needs spatially smooth conv kernels; a random orthogonal transform was *worse* than scalar.
* **Ceiling.** ≤ 0.2 MB. Expected ≈ 0, since slot 03 finds the codes locally i.i.d., though that test does not see
  global low-rank correlation.
* **Cheapest test.** Compute G per tensor on p2l2x20 and on parent2.
* **Kill line.** Net < 0.05 b/w.

### 5. Continuous REC (MIRACLE/COMBINER-style) decoded onto a 1/16-step int8 grid. Only if idea 1 shows the gap is real.

* **Mechanism.**
  * A mean-field Gaussian posterior with a learned prior and a β·KL rate term (Mean-KL parameterisation, 2307.07816).
  * 48-bit-block space-partitioning ORC, with fine-tuning between block groups.
  * Decode onto a 1/16-step int8 grid (+0.4 % distortion) and use 32-bit accumulation. The engine's 16-bit
    accumulation is why ±15 was undeployable.
* **Ceiling.** 0.254 × 9.24 M = 293 KB/copy = 0.59 MB, minus ~2 % overhead (0.135 MB) ⇒ **≤ 0.45 MB**. ≤ 0.25 MB with
  κ = 20 blocks. In the closest regime, RECOMBINER only reaches parity with quantise + entropy coding.
* **Not a repeat.** Slot 39 rejected the family on its ceiling alone. This adds measured overheads and a deployable
  int8 decode.
* **Cheapest test.** ≈ 1 GPU-h: a short variational fine-tune of p2l2x20 at KL = 3.0 b/w, one decoded sample,
  strict CE.
* **Kill line.** The sample is > 0.007 bits/token worse than p2l2x20. The arithmetic: (3.2 − 3.0 − 0.06) × 2.31 =
  0.32 MB = 0.007 bits/token. Also kill if int32 accumulation costs > 5 h.

**Stack.** At realistic values: one of {1, 5} ≈ 0.15, plus 2 ≈ 0.1, plus 3 ≈ 0.1–0.2, plus 4 ≈ 0. That is
≈ **0.35–0.45 MB**, about half of the missing ~0.8 MB, and every term is uncertain. This topic does not close the gap
by itself.

## (c) Attractive but failing here

* **Prequential / online code instead of shipped weights.** One pass of online training costs 80–325 core-hours;
  online neural codes on enwik9 reach ≥ 106.6 MB even with a GPU; memorisation is not capturable online (see above).
* **Prequential with replay streams or retraining from scratch per block** (Bornschein; Blier & Ollivier). Each replay
  stream adds a forward and a backward pass per token, and block-wise retraining costs ~2× full training.
* **Decoder-side continued training / dynamic evaluation.** Slot 07 (≤ 15 KB/h) and slot 12 (≤ 52 % recovery).
* **Learned mixture priors / soft weight-sharing** (Ullrich 1702.04008). Our adaptive coder is within 11 KB of its
  entropy; the per-row oracle is 67 KB; slot 23 found non-uniform levels no better.
* **Bayesian compression, VNQ, Bayesian Bits, VBQ.** Their ratios come from pruning whole units (our width is the
  S-optimum) or from precision allocation, which a single λ with entropy coding already does.
* **Hessian-weighted ECSQ, RD bit allocation, companding** (Choi, Gao, Radio). After retraining, uniform + entropy
  coding matches or beats them.
* **Learned transforms / neural weight codecs** (Oktay, NWC 2510.11234). They need spatial smoothness, or steer
  error in PTQ, which QAT already does end-to-end.
* **Context models of weights** (DeepCABAC/NNC, rANS forks). ≤ 67 KB oracle; the fork measured 14.6 KB/copy.
* **Post-hoc unstructured pruning + entropy coding.** Kuzmin: quantisation beats pruning on transformers even with a
  free mask; Deep Compression's indices cost as much as the values (3.2–3.7 b per nonzero).
* **HashedNets, TT/Kronecker, Monarch, BTT, BTT-MoE.** They buy FLOPs or regularisation, not capacity per stored
  bit. We have ≈ 5 h of spare time. Slot 10/25 measured sharing at ≈ 0 at full scale.
* **PRANC, NOLA, SeedLM, static hypernetworks, NeRN.**
  * A random subspace of dimension k holds ≤ ~3.6k bits, and slot 10's arm E found PRNG-frozen matrices worth
    r = 0.89 per parameter.
  * SeedLM is a random-codebook VQ (retired family) compared only with PTQ.
  * NeRN needs spatial smoothness, and our weights are i.i.d.
* **Rotational / gauge bits-back** (2410.01309). ≤ 28 KB (slot 35).
* **Side-information coding of the compressor's copy** (KLMS 2306.12625). Slot 31: ≤ 2.6 KB.
* **Trellis-coded QAT at 2 bits** (BCJR-QAT). Worse than trellis PTQ, and the wrong rate.

## (d) Open questions

1. **Capacity loss vs co-adaptation in the 0.069 bits/token int4 gap.** In data, the gap is 0.069 × 487 M =
   33.6 Mbit = 3.6 bits per parameter.
   * If quantisation had removed only memorised bits, the loss would be bounded by the capacity difference: about
     3.5 bits/param in bf16 [Morris] minus the ≤ 3.0 bits stored now, so ≤ 0.5 bits/param ≈ 4.6 Mbit.
   * That is far below 33.6 Mbit (a heuristic, since one stored bit of generalising structure can be worth many
     bits of CE). So most of the gap is likely the CE sensitivity of a function that generalises, not lost
     memorised bits.
   * A ladder rung with a held-out set of documents could split memorisation from generalisation, and say which
     lever can address which part.
2. Does DQ's state coupling hit the same failure as D4 (refilled odd levels, no rate gain) once the size term is on?
3. Does random-support sparsity's small-network penalty [Liu 2022] persist for a 6–9 M transformer at 37k
   tokens/param, where width is cheap to add but parameters are the binding cost?
4. What is the true ECSQ-to-R(D) gap at our operating point? It is 0.254 b/w at high rate and smaller at ~3 bits for
   Laplacian sources. That sets the real size of the shared pool for ideas 1 and 5.
5. Is there a cheap online *generalisation* learner on the CPU side, so that the transformer can spend its paid bits
   only on memorisation? This is outside this topic; it would be a split of roles, not a code.

## Sources

Full rows with key numbers are in `weightcoding.tsv`. The most load-bearing are: Morris 2505.24832; Voita & Titov
2003.12298; Blier & Ollivier 1802.07044; Bornschein 2210.07931; LTCB (mattmahoney.net/dc/text.html); Choi 1612.01543;
DeepCABAC 1907.11900; Haase ICIP 2020; Frantar 2309.08520 / 2502.16440; Kuzmin 2307.02973; Qiu 2406.06248;
SLTrain 2406.02214; Liu 2202.02643; Hinton & van Camp 1993; A* coding 2201.12857; space-partitioning REC 2405.12203;
COMBINER 2305.19185 / RECOMBINER 2309.17182; Neural Weight Compression 2510.11234; BCJR-QAT 2605.10655.
