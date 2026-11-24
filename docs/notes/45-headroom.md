# Slot 45 — headroom ledger: where p2l2x20 still has slack

_2026-11-24 (M2 primary slice 50–75 MB still running; its numbers go to board/log.md automatically). Code: branch `exp/45-headroom` (worktree `$HP_WORK/wt/45`), `harness/slot45/`. Evidence:
`$HP_RUNS/45-headroom/` (`lossmap1.*`, `lossmap2.*`, `q45/`, `ptq_report.txt`, `m3c_full.report.txt`, `m2_*.json`).
Methods pre-registered in board/log.md (entry stamped 14:45Z, written ≈ 13:35Z; deviations logged at 14:15Z and
15:25Z). System measured: cmix-neif 2.0 programs + the p2l2x20 container, S = 93,251,989 B, payload 85,803,957 B._

Conversions used throughout: transformer CE → S at 0.765 × 487.3 M / 8 (0.01 bits/token = 0.466 MB); coder bits
→ S 1:1; container bytes × 2. "MB" = 10⁶ B of S. The award still needs ≈ −0.80 MB beyond p2l2x20.

## Ledger

| component | upper bound if improved alone (MB of S) | measured gap / what is left | tractable part (MB) | confidence | tractability | suggested attack |
|---|---|---|---|---|---|---|
| **Transformer: weight precision** (int4 vs float, same weights) | **−3.2** (all rounding loss gone: p2l2x20 1.4175 vs parent2 float 1.3472 on the k40 sample, 0.070 bits/token; full package 0.069) | 3.2 MB, spread over all classes (+4 % prose … +12 % Unicode, relative) and over all 50 tensor groups, 30× uneven per weight | **−0.05 … −0.5** by mixed precision (emb + head +1 bit: −0.05 on slot 04's calibration; + early token mixers: −0.5 on the uniform-retention upper end); slot 40's end-of-QAT settling 0.1–0.3 (separate) | bound high; tractable part low–medium | medium: ±15 rows need an engine path (lookup table for emb, int16-widened head), then one QAT run | QAT arm with emb + head (+ layer 0–3/7/11 token mixers as a second arm) on ±15, size term on, 20 epochs from parent2 |
| **Transformer: capacity** (more parameters) | **−1.3 … −3.2** at 1.5× params, **−2.3 … −5.4** at 2×, if weights were free (slots 28/33 slopes) | weights are not free: at today's 3.0 bits/weight two copies cost more than they earn; break-even storage **1.0–2.7 bits/weight**; +50 % params also costs ≈ +7 h of run time against 5.3 h spare | ≈ 0 at today's coding (slot 28: optimum 0.9–1.0× width) | medium (slopes from fine-tunes and a ladder) | low: needs weights ≈ 1.2–3× cheaper per parameter *and* time | only together with a weight-coding gain (trellis/bits-back, lit-review idea 8) or sparse-wide MLP at equal bytes (idea 4) |
| **CPU context models + mixers + SSE + BITLSTM + SEMCACHE, as a whole** | their whole contribution over the transformer alone is **−2.9 MB** in article text (1.369 → 1.322 bits/B, −3.4 %) + the metadata blocks (2.5 MB coded without the transformer) | bound on *improving* them: see the next two rows; generic new inputs ≤ 0.05 % (slot 17), constants flat (slot 36) | — | high | — | — |
| **Final mixing / end stages** (24 final-mixer inputs + end chain, hindsight) | **≈ −0.01 MB**: a hindsight mixer over the 24 inputs and the final logit gains ≤ 0.011 % (cross-fitted ≤ 0.008 %) | static re-mixes of the 24 inputs lose 0.2–0.4 % to the online mixer; re-mixing {final, tf, fxcm, PPMd} ≤ 0.001 % | ≈ 0 | medium (early slice; the 50–75 MB slice follows) | — | none; leave the mixer |
| **Cache (SEMCACHE)** | published −744 KB for the whole cache; EG2's out-of-limit caches ≈ −0.3 MB more | slot 43 (exact kNN vs SimHash replay) not finished at the time of writing: placeholder | −0.08 … −0.22 in-limit (slot 42's EG2 subset); slot 43 decides 2b–d | medium | high for the port (running), unknown for search changes | slot 42, then slot 43's arms |
| **Preprocessing / markup** | bytes fixed by markup already seen cost **≈ 4 KB** (0.005 % of article payload); metadata blocks 2.5 MB at 1.55 bits/B with a typed-model ceiling < 0.1 MB (slot 09); tokenizer closed (slot 34) | ≈ 0 | ≤ 0.1 | high | — | none |
| **Run time** | 5.3 h spare on the reference machine (p2l2x20 executes the same instructions as the baseline: +0.04 % at 49.6 MB) | best measured buyers 48–85 KB/h (EG2 port −135 KB for ≈ 2.8 h; SEMCACHE widening 52 KB/h; the fxcm-in-text price 85 KB/h) | ≤ −0.25 … −0.45 if every spare hour is sold at 48–85 KB/h | high | the EG2 port already uses half | slot 42 |

**Reading.** Only the transformer's weight precision holds megabytes of slack (3.2 MB), and almost all of it is a
co-adaptation the quantiser has already exploited; the cheap part left is mixed precision on the few tensor groups
where rounding loss per stored weight is 5–30× the median (embeddings, head, attention projections, layer 0).
Capacity has megabytes of in-sample value but is priced out by storage and time. The CPU side, mixing and
preprocessing are at their bounds to within tens of KB.

## M1 — loss map by content class and by predictor (measured)

Classifier `harness/slot45/classify.c` on the rebuilt coder stream (501,062,281 B, sha256 c35d3073… = upstream's;
pages from `seiten.tsv`, zones from the page order). Dumps: p2l2x20 per-byte L1 dump 0–49.6 MB (job 18398061) and
0–75.2 MB (job 18454882, when it lands: `lossmap2.report.txt`); shipped 0–149.8 MB (18398058) for drift. Every
record's byte equals the rebuilt stream (0 mismatches). Full-stream split = per-class rates × class counts,
calibrated per zone to `stream_rate.tsv` and scaled to the p2l2x20 payload.

**Articles 18.9–49.6 MB, p2l2x20** (30.7 MB of stream, 5.07 MB coded, 1.322 bits/B; transformer alone 1.369):

| class | bytes % | final bits % | bits/B final | tf alone | fxcm | PPMd | CM gain (bits/B) | share of CM gain | final beats tf (bytes %) | best single expert tf/fx/pp % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| page head/comment lines | 0.83 | 0.69 | 1.096 | 1.192 | 1.400 | 1.923 | 0.096 | 1.7 % | 45.7 | 72/20/7 |
| non-English: Unicode | 0.93 | 0.48 | 0.690 | 0.714 | 1.113 | 1.481 | 0.024 | 0.5 % | 35.7 | 82/13/5 |
| non-English: interlanguage links | 1.02 | 0.63 | 0.810 | 0.860 | 1.197 | 2.048 | 0.050 | 1.1 % | 50.9 | 73/19/8 |
| tables | 4.18 | 1.74 | 0.551 | 0.597 | 0.728 | 1.321 | 0.046 | 4.1 % | 50.9 | 75/20/5 |
| templates/infobox | 5.63 | 3.21 | 0.753 | 0.797 | 1.030 | 1.658 | 0.044 | 5.2 % | 53.6 | 73/21/6 |
| links | 25.75 | 22.20 | 1.139 | 1.211 | 1.466 | 2.096 | 0.072 | 39.3 % | 54.4 | 67/24/9 |
| numbers/dates/IDs | 1.58 | 1.99 | 1.668 | 1.696 | 2.110 | 2.899 | 0.027 | 0.9 % | 51.2 | 69/20/11 |
| rare/unknown words (spelled) | 4.77 | 5.71 | 1.582 | 1.675 | 2.001 | 2.765 | 0.093 | 9.4 % | 56.6 | 68/23/9 |
| wiki markup | 4.82 | 2.11 | 0.577 | 0.596 | 0.865 | 1.688 | 0.019 | 2.0 % | 49.5 | 77/18/5 |
| prose | 50.49 | 61.25 | 1.603 | 1.637 | 2.152 | 2.737 | 0.033 | 35.8 % | 51.1 | 70/20/9 |
| **all** | 100 | 100 | 1.322 | 1.369 | 1.757 | 2.380 | 0.047 | 100 % | 52.1 | 70/21/9 |

**Full stream, p2l2x20 payload split by class** (zone-calibrated; the raw split differs by ≤ 0.4 MB per class):

| class | stream MB | payload MB | share | bits/B |
|---|---:|---:|---:|---:|
| prose | 251.3 | 52.37 | 61.0 % | 1.67 |
| links | 113.9 | 16.53 | 19.3 % | 1.16 |
| rare/unknown words (spelled) | 20.0 | 4.14 | 4.8 % | 1.65 |
| templates/infobox | 26.9 | 2.58 | 3.0 % | 0.77 |
| XML metadata blocks (transformer off) | 13.0 | 2.53 | 2.9 % | 1.55 |
| numbers/dates/IDs | 8.2 | 1.73 | 2.0 % | 1.69 |
| wiki markup | 18.9 | 1.42 | 1.7 % | 0.60 |
| tables | 19.6 | 1.38 | 1.6 % | 0.56 |
| non-English: Unicode | 9.7 | 0.86 | 1.0 % | 0.71 |
| non-English: interlanguage links | 8.1 | 0.82 | 1.0 % | 0.80 |
| page head/comment lines | 5.5 | 0.71 | 0.8 % | 1.03 |
| redirects | 3.7 | 0.40 | 0.5 % | 0.87 |
| text start (dictionary, names, census templates) | 2.3 | 0.35 | 0.4 % | 1.26 |

* **The CPU stack adds little and adds it evenly.** −3.4 % over the transformer alone in articles (≈ −2.9 MB on
  the full stream): −5.6 % on spelled words and −8 % on page heads, −2 % on prose, −3 % on markup. In MB it goes
  to prose (≈ 1.09 MB) and links (≈ 1.04 MB). The final beats the transformer alone on only 52 % of bytes; the
  transformer is the best single expert on 70 % of bytes, in every class.
* **Token types** (share of article bits): dictionary-code bytes 66 % (2.39 bits per code byte), spelled letters
  12.9 % (1.50 bits/letter), digits 3.6 % (1.44 bits/digit), spaces 4.2 %, case marks 3.1 %, markup 4.4 %.
* **Drift** (shipped, 18.9–49.6 / 49.6–75.2 / 75.2–149.8 MB): prose 1.60 / 1.74 / 1.74, links 1.13 / 1.33 / 1.32,
  numbers 1.66 / 2.12 / 2.19, templates 0.75 / 0.70 / 1.16 bits/B. The class shares of the payload move by ≤ 3
  points; no class changes rank.
* Classifier limits: 1.2 % of pages end with an unclosed template (the rest of such a page counts as template);
  links include category and image links; "prose" is everything not matched (incl. list-line text).

## M2 — hindsight mixing bound

New wide per-bit dump (`-DL1_DUMP_WIDE=1`, 96 B per coded bit: the final mixer's 24 stretched inputs, m1raw, every
end stage), p2l2x20 container. Control: the wide build's per-byte dump and checkpoints equal job 18398061's (500 of
500 common checkpoints; the last differs by the 1-byte stop flush). **Early slice 18.93–25.05 MB** (job 18456313,
analysis 18460041): 42.9 M coded bits, of which 16.5 M are transformer-live with a fresh final-mixer row; those carry
99.3 % of the coded bits (adaptive depth skips 61 % of bits, which cost 0.65 %). The pre-registered primary slice
50–75 MB (jobs 18454882 → 18460057) lands after this note; job 18460935 appends its numbers to board/log.md.

**Online chain on these bits** (bits): transformer alone 6,820,624; final mixer m1raw 6,582,473 (−3.5 %); after SSE
6,581,578 (−0.01 %); after BITLSTM 6,508,447 (−1.11 %); floor stage ±0; SEMCACHE end stages, final 6,503,993 (−0.07 %).

| hindsight fit | vs | in-sample (minus k/2-nat floor) | cross-fitted (alternate 1-MB blocks) |
|---|---|---:|---:|
| H1 one weight vector over the 24 inputs + bias | m1raw | **+0.30 %** (worse) | +0.37 % |
| H2 32 weight sets (bit position × \|m1raw\|) | m1raw | +0.19 % | +0.28 % |
| H3 gated MLP residual over H1 (24 + bit position → 32 → 1) | m1raw | +0.20 % | +0.35 % |
| H1f the same with the final logit as 25th input | final | −0.011 % | −0.008 % |
| H2f | final | −0.009 % | +0.011 % |
| H3f | final | +0.001 % | −0.008 % |
| drift check: {final, tf, fxcm, PPMd}, shipped, 18.93–49.6 MB, 215.6 M bits (H1/H2/H3) | final | −0.001 / −0.001 / −0.000 % | −0.001 / 0.000 / −0.001 % |

* **A static mixer of the same inputs, even fitted on the slice itself and even nonlinear, codes 0.2–0.4 % *more*
  than the online final mixer.** The online mixer's adaptivity and its selector rows are worth more than any fixed
  weighting; there is no hidden static structure in the 24 inputs.
* **Residual over the whole deployed chain: ≤ 0.011 % in hindsight, ≤ 0.008 % cross-fitted** → ≈ 7–9 KB on the
  83.3 MB transformer-live payload. Pre-registered line (< 0.1 %): **the mixer is at its bound.**
* What this does not bound: a better *online* learner with new contexts (selectors). Slot 36 (constants), slot 17
  (new inputs, ≤ 0.05 %) and neif's own tuning (2–7 KB per change) cover that side; nothing there exceeds tens of KB.

## M3 — transformer bounds

### (a) where the rounding loss sits (GPU, ≈ 1.45 GPU-h)
`qeval45.py` (slot 04's evaluator, many variants per process), s33-k40 document sample (every 40th document of the
whole package; stride 2 = 6.29 M scored positions). References: p2l2x20 strict 1.41751, parent2 float 1.34719
(gap 0.0703; full package 0.0688), activations float +0.0024, parent2 PTQ ±7 per-row MSE +0.247 over float.

* **QAT latents are no float model.** All groups de-quantised to p2l2x20's latent weights: +0.115 (worse); all
  groups one bit finer on the latents: +0.064 (worse). The QAT model is co-adapted to its grid; more bits without
  retraining never pay. (Run 1's per-group deq/fine splits measure this co-adaptation and are not used below.)
* **Per group, parent2 with only that group PTQ-quantised** (run 2, post hoc): the 50 single-group losses sum to
  0.234 (all at once 0.247: nearly additive). Per stored weight the loss varies 30×:

| group (bits/token per 100 k weights) | | group | |
|---|---:|---|---:|
| head (unembedding) | **0.0195** | layer 0 MLP up / down | 0.0070 / 0.0044 |
| attention layer 7 q/k/v/o | **0.0118** | token mixers layers 0–12 (KDA) | 0.0012–0.0037 |
| embeddings (token, prior, value, paket tables) | **0.0096** | MLP up layers 1–15 | 0.0014–0.0031 |
| attention layers 11 / 3 / 15 | 0.0087 / 0.0073 / 0.0014 | MLP down layers 1–15 | 0.0006–0.0030 |

  By type: token mixers 37 % of the loss, MLP up 33 %, MLP down 21 %, embeddings + head 10 %.
* **+1 bit per group** (±15 vs ±7, others float) recovers 72–75 % of each group's PTQ loss. Priced in S with two
  calibrations of how much of a PTQ gain survives QAT: (i) uniform 28.5 % (QAT closes 71.5 % of the PTQ gap) →
  emb −0.106, head −0.066, layer-0–3 token mixers −0.108, layer 0–3 MLP up −0.096, layer 4–7 mixers −0.107,
  layer 8–11 mixers −0.042 MB (sum ≈ −0.53 MB), the MLP-down and later-MLP groups do not pay; (ii) slot 04's measured
  all-groups ±15 QAT arm kept 12.5 % of the PTQ +1-bit gain → only emb (−25 KB) and head (−23 KB) pay. Table:
  `ptq_report.txt`.

### (b) free-weights bound (paper; slots 28, 33)
| source of the slope β (bits/token per e-fold of parameters) | β | ΔCE ×1.5 | ΔS ×1.5 if free | ΔCE ×2 | ΔS ×2 if free | break-even bits/weight ×1.5 / ×2 |
|---|---:|---:|---:|---:|---:|---:|
| slot 28 tie e28, raw | 0.124 | −0.050 | −2.34 MB | −0.086 | −4.01 MB | 2.02 / 1.73 |
| slot 28 tie e28, ×1.19 sharing credit | 0.168 | −0.068 | −3.17 MB | −0.116 | −5.43 MB | 2.73 / 2.34 |
| slot 33 C1 MLP ×1.5 fine-tune, full scale, e16 | 0.070 | −0.029 | −1.33 MB | −0.049 | −2.27 MB | 1.14 / 0.98 |
| slot 33 MLP ×1.5 from scratch, ladder | 0.099 | −0.040 | −1.88 MB | −0.069 | −3.21 MB | 1.62 / 1.38 |

Today p2l2x20 stores 3.00 bits/weight. Extra capacity pays only below 1.0–2.7 bits/weight (×1.2–3 cheaper), and
+50 % parameters adds ≈ +7.7 h of matmul time (15.3 h today) against 5.3 h spare.

### (c) bf16 vs int4 per content class (same 6.29 M rows, mapped to stream offsets at 100 %)
| class | rows % | int4 | bf16 | gap | gap rel. | share of gap |
|---|---:|---:|---:|---:|---:|---:|
| prose | 50.1 | 1.699 | 1.630 | +0.069 | 4.2 % | 49.1 % |
| links | 23.6 | 1.179 | 1.105 | +0.074 | 6.7 % | 24.8 % |
| templates | 5.0 | 1.080 | 1.003 | +0.077 | 7.7 % | 5.4 % |
| rare/spelled words | 3.7 | 1.737 | 1.647 | +0.089 | 5.4 % | 4.7 % |
| tables | 3.9 | 0.585 | 0.537 | +0.048 | 9.0 % | 2.7 % |
| markup | 3.9 | 0.741 | 0.701 | +0.040 | 5.7 % | 2.2 % |
| Unicode | 2.0 | 0.597 | 0.532 | +0.064 | 12.1 % | 1.8 % |
| numbers | 1.8 | 1.749 | 1.682 | +0.067 | 4.0 % | 1.7 % |
| interlanguage | 1.7 | 0.711 | 0.644 | +0.067 | 10.3 % | 1.6 % |
| page heads | 1.0 | 1.115 | 1.009 | +0.106 | 10.5 % | 1.5 % |

Rounding hurts every class; relatively most the structured, low-entropy ones (tables, Unicode, interlanguage, page
heads, +9–12 %), least prose and numbers (+4 %). By the bf16 model's own loss: tokens it predicts confidently
(< 0.1 bit, 47 % of rows) carry 8 % of the gap; 0.1–4-bit tokens carry 90 %; tokens above 8 bits get better (−5 %).

## M4 — cache
Slot 43 (offline replay: exact kNN vs today's SimHash search) was still running when this note was written; its kill
lines are in board/log.md 13:25Z. Known: the whole SEMCACHE is worth −744 KB (published pair of full runs);
ex-girlfriend 2.0's in-limit subset ≈ −135 KB (slot 37b; slot 42 is porting it).

## M5 — preprocessing oracle
Bytes whose value is fixed by markup already seen (page separator tail, closers of matched `'''`/`''` runs and of
heading `=` runs; 300 k bytes in 18.9–49.6 MB, `forced.c`) cost 277 B in that range: 0.005 % of the article payload,
≈ 4 KB over the full stream. The coder already predicts deterministic markup perfectly. The expensive classes are
not structural: prose words, link targets, spelled names and numbers.

## M6 — run time
p2l2x20's full compress took 55.19 h against the baseline's 59.93 h on the same node type, but the L1 counters show
identical work (user instructions at 49.6 MB: 1.20119e14 vs 1.20067e14, +0.04 %): the 8 % is node noise. Spare time
is therefore the baseline's: **5.3 h** at T = 1,284 (4.4–6.2 h for T 1,284–1,306). Best measured uses: EG2 in-limit
port ≈ −135 KB for ≈ 2.8 h (≈ 48 KB/h, slot 37b), SEMCACHE widening 52 KB/h (slot 06), the price of fxcm in text
85 KB/h (slot 02); all CPU scale-ups ≤ 50–85 KB/h. Selling all 5.3 h at that rate is worth −0.25 … −0.45 MB at most.

## Top components with tractable slack, and next experiments
1. **Mixed-precision QAT on the rounding-sensitive groups** (−0.05 … −0.5 MB). Arm A: embeddings + head on ±15,
   rest ±7, size term on, 20 epochs from parent2 (the p2l2x20 recipe), strict eval + NP2 export (the writer needs a
   ±15 path for these tensors; the engine: int8 lookup for embeddings, head with widened accumulation). Arm B: A +
   token mixers of layers 0–11. Kill: ΔS ≥ −30 KB with real container bytes. ≈ 40–60 GPU-h for both; a 5-epoch
   screen first (≈ 12 GPU-h) to see whether retention is nearer 12.5 % or 28.5 %.
2. **End-of-QAT settling** (slot 40, running; 0.1–0.3 MB): the same rounding loss from the other side.
3. **Spare hours** (≤ −0.25 … −0.45 MB): slot 42's EG2 port already buys about half of them; nothing measured
   buys more than ≈ 85 KB/h.

Everything else measured here is at its bound to within tens of KB: re-mixing expert outputs, deterministic markup,
the metadata blocks, and (paper) model size at today's bits per weight.
