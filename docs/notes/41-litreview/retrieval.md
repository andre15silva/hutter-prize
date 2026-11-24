# Slot 41 literature review: retrieval, caches and inference-time memory under a CPU and RAM budget

_2026-11-24. 59 papers in `retrieval.tsv`: 37 full (method and results read), 19 partial, 3 abstract only. No
compute. Most PDFs were read as extracted text by four reading helpers; the lead read the two Grave cache papers,
Neurocache, SOAR and the inverted multi-index directly, checked the key numbers, and wrote everything below. Exchange
rates are those of the brief: payload bytes are S bytes; 0.001 bits/token of transformer CE ≈ 46.6 KB; 1 h of CPU time
at the margin is worth 10–50 KB, see §(b) item 6. "Replay" below means the offline CPU harness of item 1._

## (a) Map of the sub-field

There are four families. **(1) Post-hoc non-parametric memory over a frozen LM's states**: the continuous cache (Grave
2017), its unbounded, IVF-PQ-indexed form (Grave, Cissé, Joulin 2017), kNN-LM and kNN-MT (Khandelwal 2020/2021), and
their efficiency and scoring follow-ups. Those follow-ups are adaptive retrieval and pruning (He 2021), automaton
pointers (RetoMaton), distance-dependent λ (Drozdov), locality features (Xu & Neubig), meta-k (Zheng), mini-datastores
(SK-MT) and learned rescorers (Bhardwaj). SEMCACHE is a member of this family, built online like the unbounded cache.
The literature agrees on four points:
* the best key is the post-norm input of the last FFN;
* recall at large k is already high, so scoring and gating decide the gain;
* gains are concentrated on a minority of tokens;
* approximate search can match or beat exact search.

**(2) Trained memory inside the model**: pointer-sentinel, SPALM, TRIME, Memorizing Transformers, Focused Transformer,
Landmark, Unlimiformer, Neurocache, compressive and infini-attention. They need trained weights and usually a
retrained model. The one transferable piece is TRIME's loss, which trains the *states* to be good keys and adds no
weights.

**(3) Fast weights and test-time learning** (Ba 2016, Schlag 2021, DeltaNet, Gated DeltaNet, KDA, Titans, TTT). The
architectural members are our KDA layers. The online members (Titans, TTT) are the published relatives of our
fast-weight head.

**(4) Systems.**
* ANN search under RAM limits: PQ/OPQ, IVF and the inverted multi-index, 4-bit fast-scan ADC, RaBitQ, SOAR spilling,
  graphs (HNSW, Link&Code, FreshVamana), cross-polytope LSH.
* Cheap inference: early exit, speculative decoding, Mixture-of-Depths, LUT kernels, activation sparsity.

For a single-stream, CPU-only, scored-not-sampled byte model, family (4b) mostly does not apply. Family (4a) is where
the RAM leverage is: it is IVF + fast-scan + re-rank, not graphs and not more hash tables.

## (b) Top ideas for our setting

Context for all six. In the competitors' chain, SEMCACHE gave −730 KB of S for ≈ 5 h and 2.2 GB. Ex-girlfriend 2.0
(EG2) added three changes:
* wider search: 16 probes/table, 63 entries/bucket, re-rank 512, ring 2^25;
* a second cache keyed on layer 12;
* a third cache on the same key with another seed.

The three caches together are about −290 to −330 KB of payload (note 37b, bracket (b)), at 3 × 6.16 GiB.

Per-entry cost:
* release: 131 B per entry (1 GiB of keys + 960 MiB of buckets + 112 MiB);
* EG2: 197 B per entry.

Most of that is index slots: 16 B each, one per SimHash table. Slot 16 measured that bucket depth (recall) is worth
about 7× ring size. So the lever is **recall per byte and per µs**, not capacity.

RAM available in limits ≈ 3.7 GiB for caches, made of:
* SEMCACHE's 2.2 GB;
* ≈ 1.5 GiB taken from the PPMd pool, output-neutral but +0.2–0.4 h of paging per GiB (slot 16);
* ≈ 70 MiB of neif-3.1 leak fixes.

### 1. Compact SEMCACHE index: a learned partition with fast-scan codes, replacing 16 SimHash tables

**Mechanism.**
* Index each stored key once (or twice) in a learned coarse partition:
  * an IVF or inverted multi-index (IMI 2 × 2^8 cells);
  * the codebooks are trained online by both coder sides on the first 2^20 keys, so no shipped bytes; the cost is
    ≈ 3·10^11 MAC, a few minutes once.
* Store a 16 B 4-bit PQ fast-scan code plus a 4 B entry id per list slot.
* Optionally add a SOAR second assignment, giving 40 B per entry.
* Scan ≈ 16 K codes per lookup, then re-rank ≈ 512 candidates on a 32 B refine code (8-bit PQ, or Ext-RaBitQ at
  2 bits/dim) or on the existing 64 B int4 key.
* Keep the previous-byte conditioning as a candidate filter (SEMCACHE mixes the previous byte into the bucket hash).

Per-entry and per-lookup cost:
* ≈ 77 B per entry with a 32 B refine code. That is 1.2 GiB at a 2^24 ring and 2.4 GiB at 2^25, against 6.16 GiB for
  one EG2 instance.
* Per lookup: about 8 µs of scan (≈ 0.5 ns/code fast-scan, Quick ADC), 2–4 µs of coarse search, and 10–20 µs for
  512 prefetched random refine reads. That is about 25–35 µs, against ≈ 60–80 µs all-in for the release today
  (≈ 5 h over 2–3·10^8 lookups).

**Evidence.**
* EG2's geometry row: its 50 MB screen is −5.6 KB, ≈ −90 to −160 KB at full length (37b).
* Slot 16: bucket depth beats ring size by 7×.
* Grave, Cissé, Joulin 2017: an online IVF-PQ cache of every past state, with k up to 1,024 still improving, and gains
  growing with 10^5 → 10^7 stored states.
* Faiss and Quick ADC: IVF + fast-scan + refine is the memory-bound default; graphs cost 140–260 B of links per key,
  0.1–3.5 ms per query, and support no deletes.
* IMI: R@10 0.506 at 4 ms against IVF's 0.414 at 25 ms at 8 B/vector.
* SOAR: 3.4–4.3× fewer points scanned for 95 % recall. Independent random partitions miss together, which explains
  why EG2's third, same-key cache bought only −10 to −30 KB.
* FALCONN: hyperplane LSH needs many tables or probes.

**Ceiling.**
* Recover EG2's #1 (−90 to −160 KB) and #3 (−10 to −30 KB) on the same key: −100 to −190 KB gross.
* Apply the −10 % p2l2x20 haircut (37b §3): **−90 to −170 KB**.
* The upper end needs the compact index to match EG2's recall, which is unproven.
* Bounded above by the exact-search oracle on the same ring, which nobody has measured.

**Why not a repeat.** Slots 06 and 16 only moved SimHash constants (probes, bucket depth, ring) and priced RAM at
≈ 30 KB/GiB under that index. No slot changed the index family. Slot 16 itself named "8 B slots / a candidate scan that
is not memory-bound" as what would change its verdict.

**Cheapest first test.** A CPU proxy, the "replay":
* Add a dump to an L1 build: the SEMCACHE key (128 × int4), next byte, position, previous byte and transformer top-1 p
  for a 50–100 MB text slice. This is a few CPU-h.
* In a standalone program (or on a GPU for the exact arm), replay the store and lookup rules with:
  * release LSH;
  * EG2 geometry;
  * **exact top-k cosine** (the oracle);
  * IVF/IMI + PQ ± SOAR at 1.2 GiB.
* Report recall@32 against exact, and the log-loss of a fixed-λ mixture of the cache distribution with the transformer
  distribution.
* Calibrate to bytes with EG2's own 50 MB screen for its geometry (−5,573 B) and the full/screen ratio of 37b (×25.6).

**Kill lines.**
* The exact oracle over the release ring beats release LSH by less than 60 KB full-stream-equivalent: then no index
  can pay.
* Or the compact index at ≤ 1.2 GiB and ≤ release time recovers less than half of the release → exact gap.

### 2. A second key view in a compact second index, and a post-norm key

**Mechanism.**
* With item 1's ≈ 1.2 GiB instance, a second instance on layer 12 fits where EG2's 6.16 GiB (or even the release's
  2.05 GiB) did not.
* Independently, key the main cache on the post-RMSNorm state, i.e. with the norm's gain vector. Today it is the
  pre-norm AttnRes read `r->x` (model_opt.cpp:829–830). This swap is free at run time.

**Evidence.**
* EG2 #2 (layer-12 key): −5.3 KB alone on its 50 MB screen, ≈ −75 to −150 KB at full length.
* Khandelwal Table 5 (dev, base 17.96): FFN input after LN 16.06 against 17.06 before LN; the norm is worth 1.0 of
  the 1.9 ppl gain.
* Bhardwaj: the same ordering on GPT-2.
* Xu 2023: a key that is a different view from the head's input (attention output) beats the FFN output, 19.17 against
  20.73.
* Neurocache: d 1024 → 64 costs only 13.56 → 13.89, so a second, smaller key is cheap.

Caveat: we already use cosine after subtracting the mean, which removes most of what LN does. Only the per-channel gain
is new.

**Ceiling.**
* Second view: −75 to −150 KB × 0.9 = **−70 to −135 KB**.
* Post-norm swap: 0 to −70 KB, assuming up to 10 % of the 730 KB, far below Khandelwal's ≈ 50 % because cosine
  already normalises.

**Why not a repeat.** EG2's layer-12 cache never ran in limits. A post-norm or attention-output key was never tried.

**Cheapest first test.** The same replay with the dump extended to the layer-12 read, the post-norm last-layer state
and the attention output. Compare single keys, and the union of two keys at equal total RAM.

**Kill line.** The union is worth less than 50 KB-equivalent over the best single key at equal RAM, and the post-norm
swap less than 15 KB.

### 3. Neighbour-level scoring: locality, distance-bucketed weights, several k

**Mechanism.**
* Replace the fixed per-neighbour weight exp((s − s_max)/0.02) by an online logistic score per neighbour, using:
  * a same-article flag (the coder knows article boundaries);
  * log2 age bucket;
  * fresh vs followed, and rank;
  * the cosine bucket;
  * agreement count of the next byte.
* Feed the mixer several cache distributions (k = 4, 16, 32, 128 or two temperatures), not one.
* Re-tune T whenever the search changes, because Xu 2023 shows the optimal T moves with store size and approximation
  level.

**Evidence.**
* Xu & Neubig 2022 locality: 7 parameters give −3.9 % ppl on top of kNN-LM, 19.94 → 19.16.
* Drozdov: λ by top-1 distance bucket, 16.12 → 15.50.
* Zheng meta-k: +1.75 BLEU over the best fixed k, and robust.
* SK-MT: zero-parameter λ = ReLU(1 − d1/τ), worth ≈ 4 BLEU.
* Bhardwaj: recall@1000 is already 77–96 %; precision (25–34 %) is the bottleneck.
* SPALM on enwik8: a global kNN weight *hurts* (1.02 against 1.01); a per-position gate helps (1.00).

Each gives ≈ 20–25 % more than plain kNN, but SEMCACHE's end stage already has similarity classes, agreement, age
near/far and an online AdaGrad mixer. Only the residual counts.

**Ceiling.** 5–12 % of 730 KB = **−35 to −90 KB**. Time ≈ +0.1–0.3 h (features on ≤ 160 neighbours), RAM ≈ 0.

**Why not a repeat.** Slot 36 retuned CM constants and slot 06 tried thresholds and followers. Nobody touched
per-neighbour weighting or k.

**Cheapest first test.** The replay with an online-trained per-neighbour logistic, scored by mixed log-loss. Then an
L1 run at 10–20 %.

**Kill line.** Less than 20 KB-equivalent in replay.

### 4. TRIME-style training of the key space (no new weights)

**Mechanism.** During a QAT fine-tune, add TRIME's loss (Zhong, Lei, Chen 2022):

    P(w|c) ∝ exp(E_w·f(c)) + Σ_{j in batch, x_j = w} exp(sim(g(c), g(c_j)))

* g is the last-FFN input, i.e. SEMCACHE's key.
* Positives are in-batch positions with the same next byte.
* Train with local memory disabled for 90 % of steps (their best setting).

The model learns states that retrieve well. Nothing is shipped.

**Evidence.**
* TRIME, 7 M model (8L, d128), the closest size to ours. Dev ppl: base 82.68, post-hoc kNN-LM 51.88, TRIME + external
  memory 41.50. The retrieval share of the log-ppl gain grows ×1.48.
* TRIME, 247 M model: 16.37 → 15.41.
* enwik8 with local memory only: 1.16 → 1.12 bpc. Long memory (24,576 chars): 1.05.
* "Modeling memory explicitly is essential when the model capacity is limited."

**Regime mismatch.** All of it is held-out. Ours is in-sample with a cache gain of only ≈ 0.9 %, and the key g is also
the head's input, so the loss may cost memorisation.

**Ceiling.**
* If SEMCACHE's gain grows 20–40 %: −150 to −290 KB gross.
* Any CE cost subtracts at 46.6 KB per 0.001 bits/token.
* Realistic probability of a net win: low to moderate.

**Why not a repeat.** Slot 14 fed kNN features as a transformer *input* (negative: the input absorbed the post-hoc
gain, and the deployable form was worse). Slot 26 distilled. Neither shaped the key geometry.

**Cheapest first test.** Slot 14's CPU proxy (`exp14/retr_proxy.py`, 6 × 128 byte model, post-hoc SEMCACHE analogue
already built) with a TRIME arm: M0 trained with the in-batch memory loss, then the same post-hoc kNN. About 2 h on 16
cores per seed, 2 seeds. Then a ladder fine-tune (≈ 1 GPU-h) with a replay of the dumped keys.

**Kill line.** In the proxy, (TRIME + post-hoc) beats (A + post-hoc) by less than 10 % of the post-hoc kNN gain, or by
less than the seed noise (0.02 bpc in slot 14). At ladder scale, CE rises more than 0.002 bits/token.

### 5. Fast-weight head: Titans/TTT update rule and a cheaper update to afford 8–12 blocks

**Mechanism.**
* Add Titans' momentum and data-independent decay to the FW head. Today it is normalised SGD with no decay, persistent
  across documents.
* Use TTT-style mini-batched updates: accumulate the rank-1 updates of 8–16 bytes and apply them as one small GEMM.
  This turns a per-byte GER into a cache-friendly GEMM. The point is to make EG2's 12-block head (#4) fit the time
  budget.

**Evidence.**
* EG2 #4: −2,355 B on its 50 MB screen for 12 blocks against 4, ≈ −30 to −60 KB, at "≈ 3 h" (estimated).
* FW head introduction: −71 KB for +1.0 to 2.2 h, ≈ 160 KB/h average.
* Titans 340 M: removing weight decay costs ≈ 2 ppl, removing momentum ≈ 1.97, of 26.18.
* TTT 125 M: inner mini-batch 16 against 2048 gives 12.35 against 14.05. That compares against larger batches, not
  against per-token updates, so it is a speed trick, not a quality one.

**Ceiling.** Blocks: −30 to −60 KB if the time fits. Rule changes: 10–25 % of the head's 71 KB, −7 to −18 KB.
**−35 to −75 KB in all.**

**Why not a repeat.** Slot 07 was dynamic evaluation of the transformer. The block count and the update rule of the
head were never varied by us (37b §7).

**Cheapest first test.** A CPU replay of the head: it is deterministic given the dumped MLP codes of blocks 4–15, the
final residual and the target byte, 20 MB. Run momentum, decay and mini-batch arms, and time the GEMM form.

**Kill line.** Less than 10 KB per added hour, after the mini-batched update.

### 6. Search skipping as the time source (RetoMaton and adaptive retrieval), and what freed hours buy

**Mechanism.**
* Skip the hash search when at least τ followed neighbours (SEMCACHE already follows the last 4 lookups for 24 bytes)
  are alive and agree.
* Or skip by an online logistic on: transformer entropy, followers alive, agreement, match length.

The saved lookups pay for items 1, 2 and 5.

**Evidence.**
* RetoMaton: 81 % of searches saved at kNN-LM ppl (60 % without clustering); 98 % of tokens sit inside runs of ≥ 2
  automaton-predicted tokens.
* He 2021: 50 % of retrievals removed for +0.02 ppl.

But our lookup band 0.95–0.99 is productive, at 93–96 KB/h (slot 06), so the skip must be selective.

**Value of freed hours** (the brief's question):

| buyer | rate | source |
|---|---|---|
| transformer size | 0: the S-optimum is today's width, weights cost 2 B/B | slot 28 |
| SEMCACHE wider search at the margin | ≈ 52 KB/h | slot 06 `semdeep` |
| SEMCACHE lookup band, reverse direction | 93–96 KB/h | slot 06 |
| SEMCACHE, average | ≈ 146 KB/h | landscape |
| FW head blocks | ≈ 10–20 KB/h | EG2 #4 |
| EG2 as a whole, out of limits | ≈ 9 KB/h (348 KB / ≈ 39 h, no PGO) | 37b |

An hour is worth **10–50 KB**, and more only for an index that is better per µs (item 1).

**Ceiling.** If 30–50 % of ≈ 5 h of SEMCACHE time is freed at ≤ 5 KB of loss, 1.5–2.5 h × 30–50 KB/h ≈ −45 to
−125 KB. This is an *enabler*, not additive with items 1, 2 and 5.

**Why not a repeat.** Slot 06 moved the lookup threshold. No search skip based on followers or features was tried.

**Cheapest first test.** The same replay: a skip rule against lookups saved and log-loss.

**Kill line.** Less than 30 % of lookups removed at less than 5 KB-equivalent loss.

### Sum, and the honest bottom line

Items 1 + 2: ≈ −150 to −300 KB if a compact index matches EG2's recall at ≈ 2.5–3.7 GiB. Adding items 3 and 5:
≈ −0.22 to −0.47 MB in all for the retrieval family in limits, before overlaps; centre ≈ −0.3 MB. Item 4 is a
speculative 0 to −0.29 MB on top.

That is not the −0.8 MB the award still needs, but it is the largest CPU-side pool we know of. The whole ladder starts
with one cheap measurement: the dumped-key replay with an **exact-search oracle** (item 1). It bounds items 1–3 and 6
at once.

## (c) Attractive but failing here

**Trained memory inside the model** (Memorizing Transformers, Landmark, Infini-attention, Compressive Transformer,
Focused Transformer, Neurocache cache-attention, RPT, SPALM gate):
* each needs new trained weights (paid twice) and a retrained in-sample model;
* slot 14 showed trained retrieval inputs absorb the post-hoc gain;
* the compressive memory is worth ≈ 1 % bpc on enwik8 (0.98 → 0.97).

**Indexes and storage:**
* **Graph indexes (HNSW, Link&Code, FreshVamana, NSG)**: 140–260 B of links per key, more than a whole compact entry;
  0.1–3.5 ms per query against our ≈ 30–80 µs; no deletes (a FIFO ring needs them), or heavy consolidation.
* **Bigger ring alone**: slot 16 measured 2^25 at −6 to −8 KB for +1.1 GiB. Log-linear store scaling (Khandelwal,
  Grave) is a held-out-data effect; ours is recency-limited by the index, not by the ring.
* **Cross-polytope LSH**: 1.2× over hyperplane LSH on SIFT-like correlated data, 3–4× only on text embeddings. That is
  less than switching to a learned partition, and keeps one slot per table.
* **ScaNN anisotropic loss**: aimed at MIPS with unnormalised scores. Our scoring is cosine with a hard top-k and
  T = 0.02; it matters at most inside item 1's PQ, as a second-order effect.
* **Learned compact key head (cluster-based kNN-MT, 1024 → 64)**: a trained projection is shipped bytes, and online
  PCA/OPQ gets most of it for free (Neurocache: d 1024 → 64 costs 2.4 %).
* **Datastore-to-weights (MLP Memory)** and **∞-gram suffix arrays**:
  * MLP Memory turns retrieval into shipped weights, and the in-sample transformer is already that;
  * exact-context retrieval is the match models' and PPMd's job.

**Cheap inference:**
* **CALM / LayerSkip / BiLD / speculative decoding**:
  * they save sampling latency, not compute;
  * skipped layers still need K/V and KDA state for later bytes (CALM copies hidden states and still computes K/V;
    copying K/V collapses ROUGE-L 38.2 → 23.0);
  * slot 13 found no time saved.
* **Exact ReLU² zero-skip (ReLU Strikes Back)**: already in the engine (`qsparse4_add`, model_opt.cpp:746–757).
* **T-MAC / bitnet.cpp LUT kernels**:
  * 4 bits is T-MAC's smallest win (3.1×), and that is against llama.cpp's dequantising kernels, not an L3-resident
    int4 × int8 kernel at 60 % of peak;
  * matmuls are ≈ 50 % of transformer cycles, so even 1.3× frees ≲ 3 h, worth ≲ 0.1 MB at 10–50 KB/h;
  * only interesting with 2-bit weights, which is a quantisation question.
* **TEAL / Deja Vu activation sparsity**:
  * the wins come from not loading weights (memory-bound decode);
  * TEAL at 40 % costs +5.8 % ppl on Llama-3-8B;
  * for us +0.003 bits/token (≈ 140 KB) already outweighs ~4 h × 30 KB/h.
* **Mixture-of-Depths**: the only skip that also skips K/V and state, but it needs a from-scratch in-sample retrain
  (40 GPU-h ladder) with routing. The freed time has no buyer above ≈ 50 KB/h, so the net is ≤ 0.1 MB against a CE
  risk.

**Others:**
* **Adaptive kNN-MT meta-network or Bhardwaj rescorer trained offline**: tiny, but trained on data the cache does not
  see the same way. The online version is item 3. The Bhardwaj rescorer costs 60 ms/token.
* **Pointer-sentinel / continuous cache over the local window**: the attention window (2048) and the match models
  already cover the local part. Grave's own WT-103 gain falls to 16 % with more training data.
* **SK-MT text-level mini-datastores**: needs re-encoding retrieved contexts with the transformer, i.e. more
  transformer rows, the costliest resource.

## (d) Open questions

1. **The exact-search oracle.** How much does exact top-32 cosine over the release ring beat release LSH, and EG2's
   geometry? This single number prices items 1–3 and 6. Xu 2023 (approximate beat exact, 19.17 vs 19.74, when the
   store is the LM's training data) and Bhardwaj (recall is not the bottleneck) both warn it may be small *in-sample*.
   EG2's measured gains say otherwise. Only the replay can settle it.
2. **Where SEMCACHE's gain sits.** By neighbour age, same article or not, fresh vs followed, and n-gram overlap with the
   query context. Drozdov: removing ≥ 8-gram overlaps cut kNN-LM's gain from 2.5 to 0.6 ppl. Part of ours may duplicate
   the match models, and only the rest is reachable by better search.
3. **Distraction.** Does neighbour precision fall as the ring grows (Focused Transformer)? This decides whether a bigger
   store needs locality weighting (item 3) to pay at all.
4. **Online codebook drift.** Keys from the first 2^20 lookups train the IMI/PQ codebooks. Is one refresh (say at
   2^23 entries) worth its re-encode time?
5. **Time split of SEMCACHE.** Bucket scan, re-rank, followers and end stage have never been profiled separately
   (landscape: "not measured in the final form"). Item 1's µs estimates assume the scan dominates.
6. **TRIME in-sample.** Does a contrastive term on g(c) conflict with memorisation in a 37k-tokens/param model?
   Nothing in the literature tests that regime.
7. **Interaction with p2l2x20 and with each other.** EG2's own #1 + #2 screen was 98 % additive. Items 1–3 share one
   cache gain and cannot add beyond EG2's ≈ −330 KB plus whatever the oracle shows on top.
