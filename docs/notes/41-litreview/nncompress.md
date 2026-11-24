# 41 / nncompress — neural and hybrid lossless text compression, online adaptation

_2026-11-24. Reading only, no compute. Per-paper rows: `nncompress.tsv` (62 rows: 58 new, 4 deeper re-reads of
brief-listed papers marked "[re-read]"). Exchange rate as in the brief: 0.01 bits/token = 0.466 MB of S
(K = 46.6 MB per bit/token, coder pass-through 0.765 included); 1 container byte = 2 bytes of S._

**Read depth (new papers): 28 full, 28 partial, 2 abstract.** "Full" means the method section and the main results
tables were read. Most "partial" rows are web docs or READMEs with no ablations, papers whose arXiv HTML was cut at
100 K characters, or summaries missing hyper-parameters. The reason is in each row.

## (a) Map of the sub-field

Neural lossless text compression splits into four regimes, and the question that separates them is who pays for
the model.

1. **Online from scratch.** Nothing is shipped; the model is trained while coding.
   * Examples: NNCP v1–v3, tensorflow/jax-compress, TRACE → OREO → PAC → MSDZip/EDPC/FADE, StateSMix.
   * These need GPU-days. The best result, NNCP v3.2, is 106.6 MB on enwik9 after 2.8 days on an RTX 4090. The
     fast GPU family is stuck at 1.24–1.5 bpb.
2. **Large pretrained LLMs whose weights are not counted.** Examples: LLMZip, FineZip, ts_zip, Nacrith,
   LMCompress, Delétang's Chinchilla.
   * They reach 0.64–1.1 bpb only by leaving 0.17–14 GB of weights out of the score.
   * Delétang's weight-adjusted rates (Llama-2-7B: 1408 % on enwik9) close this regime.
3. **Small model trained in-sample, weights counted.** Examples: DeepZip, DZip's bootstrap, L3TC's ACR column, and
   the whole fx2-cmix-T → neif line.
   * This is the only regime that wins at enwik9 scale with weights paid.
   * Every LTCB entry above 97 MB belongs to it, combined with a cmix context-mixing (CM) bank.
   * Large paid GPU models lose by ≥ 12 MB: altxs pays 13.5 MB for its decompressor to reach a 93.4 MB payload;
     DNA-4 (RWKV-7) has 12.4 MB of int4 weights.
4. **Mixing theory.** PAQ/cmix logistic mixing is geometric pooling [Mattern 2012]. Gated linear networks [Veness
   2017/2019] generalise it: weight sets chosen by contexts, here halfspaces of side information. SSE/APM refines
   the mixed probability.

**Online adaptation.** Dynamic evaluation [Krause 2018/2019], TTT layers, Titans, TTT-E2E and TTT-NN all report
gains on held-out or shifted text. Krause's own time-scale analysis shows the gain on Hutter-Wikipedia peaks at
2–3 k characters of context, i.e. it is within-document information. Revisiting dynamic evaluation (2403.01518)
shows the gain shrinks and then reverses as the model is fine-tuned toward the target distribution. FineZip's
in-sample LoRA buys only ≈ 8 % even at 8 B. These three facts explain slot 07's −0.002 bits/token.

**What differs from slot 07.** TTT-E2E [Tandon et al. 2025] shows that test-time updates of a model trained without
them help little; in its toy example, naive TTT ≈ baseline. Training *through* the online learner is what pays:
−0.022 nats against −0.009 for a plain TTT layer, at 760 M. Neif already contains a cheap online learner, the
fast-weight (FW) head, which is worth ≈ 0.07–0.5 MB today, and that learner has never been in the training loop.

## (b) Top ideas for our setting

### 1. Train the transformer through the coder's fast-weight head (end-to-end / meta-learned TTT, cheap form)

* **Mechanism.**
  * The FW head is one fixed online learner:
    * NLMS on a float ΔW;
    * inputs are the top-32 ReLU² codes of MLP blocks 12–15;
    * per-feature RMS preconditioning;
    * κ schedule;
    * state kept across documents (`ex-girlfriend/docs/FAST_WEIGHTS.md`).
  * Its update is closed-form: a softmax-gradient outer product. So it can run inside training over chains of
    consecutive documents in stream order (the dump package is in stream order), with gradients flowing into the
    transformer and into a few learnable scalars (κ0, κ decay, a forgetting rate).
  * Loss: CE(main) + β·CE(fixed mixture of p_main and p_FW).
  * The static model learns features on which the online learner works well. It can also stop spending its scarce
    int4 capacity on local or topic-drift statistics that the head learns online. That is TTT-E2E's mechanism, in
    the one place where online learning costs us no extra CPU.
* **Evidence.**
  * TTT-E2E (2512.23675) Table 1, 760 M, 8 K context:
    * sliding-window attention (SWA) 2.827;
    * TTT-KVB 2.818;
    * TTT-E2E 2.805;
    * the same architecture with TTT switched off: 2.825.

    Fig. 2 toy: TTT on a statically trained model ≈ baseline, E2E ≈ full attention.
  * TTT layers (2407.04620) Table 1: a learnable inner learning rate gives −0.36 ppl and mini-batch updates −2.7 ppl.
  * Slot 07: post-hoc adaptation of our statically trained model gives −0.0025 bits/token at most.
  * The FW head already earns its keep despite in-sample training, so the stream has online-learnable structure
    that the static model leaves behind. Three estimates of its value:
    * −71 KB S, the upstream pair with the 1.0 transformer;
    * ≈ −0.005 bits/token = 0.23 MB, slot 07's replay;
    * +0.47–0.65 MB on removal, the slot 02 preliminary ledger, which overestimates by 30–80 %.
* **Ceiling.**
  * Assume E2E training multiplies the head's value by 1.5–2.5×. The TTT-E2E/KVB gain ratio is 2.4; this is
    judgement, not transfer.
  * Extra = (0.5–1.5) × 0.005 bits/token = 0.0025–0.0075 bits/token × 46.6 MB = **0.12–0.35 MB**.
  * Run time is unchanged (same inference rule) and the extra bytes are a few scalars.
  * If the static model also cedes capacity, there is upside beyond this; the sign of that effect in-sample is
    unknown.
* **Not a repeat.**
  * Slot 07 adapted a frozen, statically trained model. That is exactly TTT-E2E's "naive" arm.
  * Slot 10's cross-document carry fed the previous page into attention. It hurt because the restart signal is
    worth more than the neighbour's text. Here the main path is untouched: the head is a separate distribution
    mixed by the CM.
  * Slot 09's "complementary objective" was aimed at the CPU models in general and was never measured.
  * Slot 26 (distillation) and slot 37 (multi-token prediction, MTP) are different losses. No slot has ever put
    the FW head into training.
* **Cheapest first test.**
  1. **CPU, about 10 core-hours.** Run `harness/gpu/dyneval/fwsim.py` replay (branch `exp/07-dyneval`) with the update applied once per
     b = 16 / 64 / 256 bytes, the gradient taken at the chunk start, on slices A19 and B150. This measures how much
     of the head's value survives the chunked form that training can differentiate cheaply. TTT's mini-batch and
     LaCT both rely on that form.
  2. **GPU, about 2–4 GPU-h, a ladder-style fine-tune.** Use a contiguous ~30 M-row article slice, starting from
     p2l2x20's state.
     * Arm A, control: plain CE.
     * Arm B: CE + β·mixture-CE, with the FW recursion over chains of ~64 K rows, reset at chain start.
     * Score both arms in-sample on the slice with the engine-exact per-byte fwsim mixture.
* **Kill line.**
  * (1) Less than 50 % of the head's replay gain survives at b = 64, and no exact sequential form is affordable in
    training.
  * (2) Arm B's mixture CE is not ≥ 0.001 bits/token better than arm A's (≈ 47 KB).
  * (3) Arm B's main CE gets worse by more than its FW gain.

### 2. Upgrade the FW head's online rule: forgetting, prior-decay, schedule (CPU only)

* **Mechanism.** Today ΔW never decays and κ floors at 0.0015. The literature's online memories add two things:
  * a forgetting gate, ΔW ← (1−α_t)ΔW [Titans];
  * decay toward the trained point, scaled per feature by the RMS of gradient statistics [Krause 2018: RMS-norm
    "global prior" decay].

  Bornschein (2210.07931) adds parameter EMA, and DZip/TRACE show online learners keep improving with stream
  length, so the late-stream κ is worth retuning. Cheap arms:
  * (a) a lazy global decay, applied as one scalar multiplier on ΔW: O(1);
  * (b) RMS-scaled per-column decay applied when a column is written: O(nnz);
  * (c) κ floor and schedule for the late stream.

  Momentum and EMA need a second 2.25 MiB matrix pass: +≈ 1 h, which is too dear unless the gain is large.
* **Evidence.**
  * Titans Table 5: removing weight decay costs +2.03 ppl and removing momentum +1.97, at 27.0 ppl.
  * Krause 2018: decay to the global prior beats plain SGD dynamic evaluation (PTB 76.2 → 71.7).
  * Against: ex-girlfriend's own head screens were tiny (RMS preconditioning −133 B at 20 MB, schedule −156 B), and
    EG2's blocks 4–15 gave −2.4 KB per 50 MB.
* **Ceiling.** 10–30 % of the head's ≈ 0.005 bits/token = 0.0005–0.0015 bits/token = **23–70 KB** at ≈ 0 CPU for
  arms a–c. Realistically the low end.
* **Not a repeat.** Slot 07 §7 lists "adapt the fast-weight head's own hyper-parameters" as untried. Slot 36
  retuned the CM constants, not the head.
* **Cheapest first test.** fwsim replay on A19 and B150 (CPU, ≈ 10 core-hours); rank arms by mixture-CE.
* **Kill line.** No cheap arm reaches −0.0003 bits/token on both slices (≈ −14 KB).
* **Interaction.** Idea 1 would learn these scalars instead of hand-tuning them. Run idea 2 first: it is free and
  it defines idea 1's learnable parameter set.

### 3. GLN-style halfspace gating of mixer weight sets by the transformer's state

* **Mechanism.** Select the weight row of one layer-0 mixer (or of the final mixer) by m = 4–6 sign bits of random
  projections of the transformer's last-layer state.
  * These are the SimHash halfspaces SEMCACHE already computes on lookup rows; computing them on every row costs
    6 dot products of length 192.
  * The weights are learned online by the usual OGD. Nothing is shipped; the projections come from a seed.
* **Evidence.**
  * GLN (1910.01526, 1712.01897): random-halfspace gating of geometric mixers reaches batch-model density online.
  * PAQ8's context-selected weight sets [Knoll & de Freitas 2011].
  * Neif 2.0's transformer-confidence row and its extra final-mixer rows: −3.3 KB at 11 % and −6.4 KB at 30 %.
* **Ceiling.** **20–80 KB**, time ≈ +0.1 h.
  * Bounded above by slot 17's screen of new CPU contexts (≤ 40 KB before CPU cost).
  * Also bounded by the overlap with BITLSTM, which already reads a 32-value projection of the state, but offline.
* **Not a repeat.**
  * Slot 36 tuned rates, not contexts.
  * Slot 17 screened byte and bit contexts, not hidden-state halfspaces.
  * Slot 11 found offline final-stage nets overfit richer inputs. This is online and has no shipped weights.
* **Cheapest first test.** An L1 partial coder run to 10 % (≈ 5 core-hours) with m = 4 and m = 6 on one mixer.
* **Kill line.** < −8 KB at 10 %, which is < −50 KB at full length after the ≈ 25 % linear-extrapolation
  overestimate.

**Nothing else in this topic has a credible positive ceiling.** The stack of the three is ≈ 0.15–0.5 MB at best.
That is useful against the −0.8 MB still missing, but this topic does not close the gap alone.

## (c) Attractive but fails here

* **Online-from-scratch neural compressors** (NNCP, tensorflow/jax-compress, TRACE/OREO/PAC/MSDZip/EDPC/FADE,
  StateSMix): they need a GPU for days, and the best is 106.6 MB. A CPU-trainable net is far too weak (StateSMix is
  worse than xz at 100 MB; slot 12 tier 3).
* **LLM compressors** (LLMZip, FineZip, ts_zip, Nacrith, LMCompress, AlphaZip): weights of 0.17–16 GB are unpaid;
  Delétang's adjusted rate for 7 B is 1408 %.
* **Bigger or higher-precision paid models** (altxs, DNA-4, tufazip; makimono's 5–7-bit weights: archive −0.30 MB
  but compressor +0.77 MB): the market says no. Slot 28 agrees.
* **Full dynamic evaluation or in-model TTT on the CPU** (Krause, Titans, LaCT, TTT-E2E as deployed): a backward
  pass through even the last 4 MLPs costs ≈ 2 × 2.5 h × 2–4 = 10–20 h, and adapted layers lose their int4
  kernels. In-sample, the post-hoc gain is ≈ 0 (slot 07).
* **TTT-NN** (Hardt & Sun): a full fine-tune per sequence on retrieved neighbours. The in-sample model already fits
  those neighbours; SEMCACHE takes the cheap share.
* **Hebbian softmax:** it helps only classes with < 10 K occurrences; a 208-byte vocabulary has none.
* **Continuous cache / kNN-LM:** that is SEMCACHE (retrieval topic).
* **Product-of-experts steering (2511.10660):** in-distribution −0.01 percentage points; the CM mixer already does
  more.
* **Per-document adapters as side information** (SARP-FT, MAC, CaMeLS): ≈ 0 in-domain (slot 17).
* **Prequential/replay tricks** (Blier, Bornschein): built for learning from scratch. Forward calibration ≈ the
  SSE/recalibration already in place (slot 11).
* **Patch/hierarchical byte models** (MEGABYTE, SpaceByte, MambaByte): they save FLOPs, not paid parameters, and
  freed hours have no buyer. Word units lost (slot 34).
* **RWKV/MoE compressors** (L3TC HiRA, OmniZip MoE): HiRA is a training-speed aid; MoE adds paid parameters.
* **Auxiliary losses** (Al-Rfou: intermediate layers −0.096 bpc held-out at 64 layers): an optimisation aid for
  very deep nets. MTP lost (slot 37); block tweaks were learning-speed only (slot 32).
* **Online byte LSTM beside the frozen transformer** (cmix v12 −1.26 MB on a CM-only base; rata-cmix; fx-deepmix):
  neif 2.0 measured +6.4 KB from removing it, for 2.2–4.8 h saved.
* **Confidence skips** (Nacrith, TRACE's back-prop controller): time only (slot 18); freed hours have no buyer.
* **CDF precision** (Nacrith 1.817 → 1.300 bpb): it fixes a broken 16-bit baseline; our coder loses < 10 KB
  (slot 13).
* **Skip/sparse context trees:** ≈ 0 on English text.
* **Linear vs geometric mixing:** already geometric. EKF on the second mixer layer is −0.2 % on Calgary.
* **Multi-token heads for decode speed:** bpb doubles.
* **DZip bootstrap + online supporter:** this is today's design (shipped transformer + FW head + CM).

## (d) Open questions

1. What does the FW head learn: topic drift along the article order, or within-document recency that KDA misses?
   A per-zone and per-position-in-page split of its replay gain answers this. If the gain is within-document,
   idea 1 competes with KDA and its ceiling drops.
2. Does an in-sample, 700-epoch model actually cede capacity to an online learner? All TTT evidence is held-out.
   Idea 1's slice test is the first measurement.
3. Retrieval-conditioned online updates, a cheap TTT-NN: use SEMCACHE's neighbours as extra NLMS examples for the
   FW head. This needs the neighbours' MLP codes, ≈ 256 B per entry, i.e. GiB of RAM. Is a key-only variant worth
   anything beyond SEMCACHE's direct kNN prediction?
4. No isolated ablation of cmix's online LSTM exists. The only figure is the bundled v11 → v12 step: −1.26 MB on
   enwik9, +51 % time. The same is true for starlit's reordering and fx2-cmix's levers: there are no
   per-technique byte gains.
5. Delétang Table 2 reports 6.4 % raw on enwik9 for a 38 M ASCII model, far below its 3.2 M model's 17 %. The
   training setup for that table is not stated. If it is in-sample, it is one more point for the size-vs-in-sample
   curve; it does not change slot 28.

## (e) Technique ledger: what moved bits on enwik-like data, and whether neif 2.0 has it

| technique | source | size on enwik-like data | in neif 2.0? |
|---|---|---|---|
| geometric (logistic) mixing vs linear | Mattern 2012 | −2 % (Calgary) | yes |
| adaptive mixer weights / context-selected weight sets | Mahoney 2005; Knoll 2011 | −4.3 % paq2→paq4 (Calgary, confounded); sets not isolated | yes |
| SSE/APM | Mahoney 2005; Knoll 2011 | ≈ −1 to −2 % (confounded) | yes (+ floor, end stages) |
| PPMd as a model, and as transformer input | cmix v11; fx2-cmix-T | v10→v11 −0.28 MB enwik9 (bundle) | yes |
| online byte LSTM in the CM | cmix v12–v13 | −1.26 / −1.24 MB enwik9 per version (bundles) | removed (+6.4 KB) |
| dictionary/word preprocessing | cmix, phda9, NNCP | TRACE attributes its gap to NNCP/cmix to it | yes |
| article reordering by similarity | starlit, fx2-cmix | starlit bundle −1.32 MB; leader's order ≈ 1 MB vs random (slot 09) | yes |
| offline pretrained transformer replacing the online LSTM | fx2-cmix-T | −9.2 MB S | yes |
| size term on the weight code during QAT | zmix, beehive | −590 KB (beehive proxy) | yes |
| more weight bits (5–7) | makimono | archive −0.30 MB, compressor +0.77 MB: net +0.48 MB | no (correctly) |
| byte (ASCII) units over BPE at small size | Delétang Tab 2 | 6.4 vs 9.0 % (38 M) | yes |
| kNN cache over hidden states | Grave 2016; neif SEMCACHE | −730 KB S | yes |
| online fast-weight head on a frozen model | DZip (supporter −0.126 bpc); ex-girlfriend | −71 KB S (upstream pair) | yes |
| delta-rule linear attention | Schlag 2021 | −2.8 ppl (WT103 small) | yes (KDA) |
| dynamic evaluation | Krause 2018/2019 | enwik8 held-out −0.16 bpc (LSTM), −0.053 (TXL) | no: ≈ −0.002 in-sample (slot 07) |
| online-from-scratch transformer with periodic retraining | NNCP v2/v3 | enwik9 106.6 MB on GPU | no (CPU budget) |
| byte-grouping, shared FFN, ordered mask | TRACE, OREO | +0.79 / +0.19 / +0.57 ratio (online GPU regime) | no (other regime) |
| HiRA reparameterisation, MoE | L3TC, OmniZip | −0.67 CR points (200 K model); −0.07 bpb (4.8 M) | no (training-speed aid / paid params) |
| intermediate-layer and multi-target losses | Al-Rfou 2019 | −0.096 / −0.006 bpc (held-out, 64 layers) | no (MTP lost, slot 37) |
| training through the online learner (E2E TTT) | TTT-E2E 2025 | −0.022 vs −0.009 nats (plain TTT layer), 760 M held-out | **no → idea 1** |
| forgetting gate / momentum in the online memory | Titans 2025 | +2.0 / +2.0 ppl when removed (27.0) | **no → idea 2** |
| halfspace-gated weight sets on side information | GLN 2019 | not measured on text | **no → idea 3** |

## Sources

Full list with per-paper numbers, regime and verdict: `docs/notes/41-litreview/nncompress.tsv`. LTCB entry texts
were read from https://mattmahoney.net/dc/text.html on 2026-11-24 (altxs, DNA-4, tufazip, makimono, zmix,
rata-cmix, fx-deepmix, cmix version table).
