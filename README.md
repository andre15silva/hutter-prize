# Hutter Prize attempt

Goal: take the top of the [Hutter Prize](http://prize.hutter1.net/) leaderboard (lossless
compression of `enwik9`, the first 10⁹ bytes of English Wikipedia) by a significant margin.

This page is the human-readable status of the project. It is updated as results come in;
everything stated as a result here has been measured, and the evidence is linked.

_Last updated: 2026-12-04_

## Where we stand

**Compute (Dec 4):** the project's two Slurm accounts closed around Dec 1, so nothing ran from Nov 30 to Dec 4. Work now runs on
the group allocation `berzelius-2026-371` with a cap of about 100 GPU-h per month (it was ≈ 750 per week), so only a few
GPU tests fit per month. A full compression or decompression run is CPU-only but not free: ≈ 7.5 GPU-h each at the
billing rate (2 logical CPUs for ≈ 60 h).

| | S = compressor + archive (bytes) | status |
|---|---:|---|
| Official awarded record (fx2-cmix-transformer, Jul 2026) | 100,424,672 | what the prize page shows |
| **Best pending valid entry (cmix-neif 2.0, 30 Oct 2026)** | **93,388,956** | **the real number to beat**. Passed the committee's tests on 3 Dec and is open for public comment; the next award needs 1 % better. No better entry announced as of 7 Dec ([docs/community.md](docs/community.md)) |
| Minimum for an award if that entry is accepted (−1 %) | 92,455,066 | |
| Previous verified | 93,190,774 (−198,182 B) | `stk1` (slot 40: `p2l2x20` with its oscillating int4 codes frozen, then one epoch of upstream's low-learning-rate stage). Full compression (archive 89,407,434 B, compressor 3,783,340 B) and round-trip decompression exact (sha256 159b8535…), peak RSS 9.78 GiB; the extrapolation said −211 KB. Previous: `p2l2x20` 93,251,989 (−136,967 B), also verified. About 1/5 of the award margin |
| **Our best, verified: slot 80 candidate** | **92,961,110 (−427,846 B)** | weight-decay-0 model + slot 40's finish + the combined candidate's CPU changes (slot 80). Archive 89,193,214 B, compressor 3,767,896 B: −139,896 B vs the combined candidate (predicted −130 KB, band −108…−146). **Round trip exact** (decompress Dec 10, sha256 159b8535…). Wall time on our nodes: compress 48.65 h, decompress 48.33 h; peak RSS 9.79 GiB (limit 10). Projected reference-machine time ≈ 52.1 h (slot 88; 95 % 50.0–54.3 h). About 46 % of the award margin; 506,044 B still to go |
| **Slot 80 candidate, run time (slot 88, Dec 7–8)** | ≈ 52.1 h projected | Partial-run crossover against the published cmix-neif 2.0 build on the same pinned cores (4 nodes, 16 runs, identical bytes between copies): +2.85 % instructions (exact), ≈ +1.5 % cycles per instruction. Decompressor projected at **52.11 h (95 % interval 50.03–54.29 h)** against our ≤ 53.5 h rule and the 54.52 h limit: **inconclusive** by the pre-registered rule (other jobs on the nodes caused bursts of noise). A fresh PGO profile gave no resolved speed-up (cycles 0.984, interval 0.944–1.026); speculative batching (≈ 1.5–2 h) was costed but not built. 131 core-h |
| **Combined candidate, round trip exact** | **93,101,006 (−287,950 B)** | `stk1` + no BITLSTM reset + half-size second cache on layer 12 (slot 50). Archive 89,316,982 B, compressor 3,784,024 B; predicted 93,081,000 (band 93,038,000–93,116,000). Decompression exact (Nov 30), peak RSS 9.78 GiB. Run time: **52.6 h projected, a PASS by the pre-registered rule (≤ 53.5 h), but low confidence**: +2.63 % instructions (exact), and in a same-node test two identical control runs differed by 21–36 % in cycles, so the projection's range is 45.7–61.7 h. A decisive timing is deferred to the final submission candidate. About 31 % of the award margin |
| Baseline verified end to end on our cluster | 93,388,956 | our build compresses enwik9 to an archive **byte-identical** to the published one, and the published archive decompresses to enwik9 (59.9 h / 61.7 h on our slower nodes; peak memory 9.79 GiB) |

### Every attempt so far

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/progress-dark.svg">
  <img src="docs/img/progress-light.svg" alt="Chart titled 274 experiments by a swarm of AI agents on the Hutter Prize (enwik9): KB saved versus cmix-neif 2.0 for every attempt, over time and by area. The best measured result rises in steps: +137 KB (longer quantization-aware training), +288 KB (frozen 4-bit weights plus CPU tweaks), +428 KB (no weight decay while training the 4-bit model; S = 92,961,110 B, ratio 10.76x, exact round trip), 506 KB short of the award line at +934 KB. By area: retraining the transformer 30 of 61 above zero; editing weights 3 of 27; spending more CPU time 7 of 30; fresh-eyes explorers 20 of 156." width="880">
</picture>

**How to read it.** Each dot is one attempt; its height is the KB of score it saves against cmix-neif 2.0 (higher is
better; the dashed line is the award). On the left, dots sit at the time the result came in; on the right, the same dots
are grouped by area. **Filled blue** = measured on the full data; **hollow** = estimated from a slice (dashed rings:
predicted or superseded), which can still move by tens of KB (`stk1` fell from +250 to +211 KB once scored with the real
coder). The blue step line is the best measured result so far, with each step labelled in plain words: +428 KB (the
slot 80 candidate, full compression run, exact round trip), 506 KB short of the award. Results worse than −500 KB sit
in the shaded band at the bottom. Most of the gain has come from the transformer; the CPU side added ≈ 90 KB through two
changes ported from ex-girlfriend 2.0 (slot 42), and other CPU-side ideas sit at or below zero. The chart is 16:9 with
large type so it can be posted as an image (`docs/img/progress-{light,dark}.png`). Data:
[board/attempts.tsv](board/attempts.tsv). Chart: `python3 harness/analysis/plot_progress.py`.

### The same attempts, against what they cost

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/progress-compute-dark.svg">
  <img src="docs/img/progress-compute-light.svg" alt="Four panels with the same y axis (KB saved vs cmix-neif 2.0) and the best measured result as a step line, against (a) calendar time, (b) cumulative GPU-hours, about 1,105 in total (736 A100-h plus 5,915 CPU core-h at 1/16), (c) cumulative LLM tokens of all agents, 3.2 billion, and (d) number of experiments, 247. The best result is +428 KB; the award line is +934 KB." width="880">
</picture>

Most agent tokens were spent in the first ten days (2.9 of 3.2 B by Nov 28), when the swarm was widest. The last step
(+288 → +428 KB) cost ≈ 0.13 B tokens and ≈ 86 GPU-h, mostly one GPU training run. Data: [board/compute_series.tsv](board/compute_series.tsv)
(`python3 harness/analysis/compute_series.py`: our Slurm jobs by working directory, tokens from the agent
transcripts). Chart: `python3 harness/analysis/plot_compute.py`.

The prize page lags reality. Since July 2026 a dozen entries have appeared, all following the same
recipe: a classical context-mixing compressor (the cmix lineage) plus a small transformer that was
**pretrained offline on enwik9 itself** and is shipped inside the programs (so its weights are
paid for twice in the score). The best of them is cmix-neif 2.0. See [docs/rules.md](docs/rules.md).

## What has been done

| date | step | outcome |
|---|---|---|
| 2026-11-18 | Read the rules, the leaderboard, the benchmark page and the community discussion | Target identified: 93,388,956, not 100,424,672. Details: [docs/rules.md](docs/rules.md), [docs/community.md](docs/community.md) |
| 2026-11-18 | Technical survey of the six frontier source trees | [docs/landscape.md](docs/landscape.md): where every byte and hour of the leader goes, what was measured and how, what the authors left open |
| 2026-11-18 | Build environment (Apptainer, upstream's pinned toolchain) | **Our build of cmix-neif 2.0 from source is byte-identical to the published compressor** (sha256 `976bf2d3…`) |
| 2026-11-18 | Measurement harness for rule-faithful full runs (one pinned core, local disk, whole-process-tree memory) | smoke-tested; baseline runs launched |
| 2026-11-18 | Training-data pipeline (the compressor dumps its own training rows) | runs on the cluster; **our coder stream matches upstream's published hash** (501,062,281 bytes, sha256 `c35d3073…`) |
| 2026-11-18 | GPU software stack for the transformer trainer | verified on an A100 node |

## In progress

| what | why | status |
|---|---|---|
| Watching GPU runs live ([protocol §7](docs/protocol.md)) | a collapsed run was once visible after 3 minutes but caught after 16 epochs | watcher sweeps every run every 10 min (alarm-only) |

## Results so far

| date | finding | evidence |
|---|---|---|
| 2026-11-18 | **Our build of cmix-neif 2.0 is byte-identical to the published compressor** | board/log.md |
| 2026-11-18 | Our transformer training data and evaluator **reproduce upstream exactly on the full data** (1.4050719 bits/token vs 1.40507; same 487,298,491 positions) | board/scoreboard.tsv `L0-full-shipped-strict` |
| 2026-11-18 | Where the 49 h of run time go: transformer 26.5 h, text context models 12.9 h, rest ≈ 10 h | docs/notes/02-l1-harness.md |
| 2026-11-18 | **Shrinking the shipped weights after training does not pay**: all 16 variants tested lose more than they save | docs/notes/03-weights-stream-anatomy.md |
| 2026-11-19 | **Our own full-precision transformer: 1.3477 bits/token** after a 60-epoch fine-tune (~36 GPU-h) from the shipped weights — 0.030 better than the model upstream actually quantised (1.3774) and 0.003 from upstream's best (1.3450, ~430 GPU-h chain) | board/scoreboard.tsv `L0-full-recovery60` |
| 2026-11-18 | A competitor fork's claimed 90.97 MB is not credible: its weights score 2.29 vs 1.28 bits/token on our evaluator | board/log.md |
| 2026-11-20 | **Quantisation-aware retraining reaches and slightly beats the shipped model**: 20 epochs from our parent +11 KB; from a parent matching upstream's (1.34495 bits/token) +33 KB. 40 epochs: no further gain. Restarting from shipped: −51 to −200 KB | board/scoreboard.tsv `L0-qat20-*`, docs/notes/04-quantisation-gap.md |
| 2026-11-20 | The size penalty empties the odd quantisation levels (±1 used by 0.06–1.9 % of weights), so the quantiser effectively runs on a coarser grid; the per-row step sizes are not trained by the size term | board/log.md (slot 04) |
| 2026-11-20 | **The CPU side is close to saturated**: new context models (≤ 0.05 %), larger final mixers, re-mixing, faster code, precision floors, article order, multi-stream decoding, per-document side information: all ≤ 30 KB or negative | docs/notes/09…19-*.md |
| 2026-11-24 | **Only one part of the system still has real slack: the transformer's weight precision.** Headroom audit of the best model: rounding to 4 bits costs 3.2 MB, and the loss per stored weight is 30× uneven (worst: output head, attention layers 3/7/11, embeddings). Everything else is at its bound to within tens of KB: a mixer fitted with hindsight on the same inputs gains ≈ 0 (the online mixer is already better than any fixed weighting), markup the coder could predict costs ≈ 4 KB, a bigger model only pays below 1.0–2.7 bits/weight. Bits are 61 % prose, 19 % links. Next: mixed-precision QAT (+1 bit where rounding hurts most), worth −0.05 to −0.5 MB | docs/notes/45-headroom.md |
| 2026-11-25 | **Two end-of-training fixes stack, but only half the gain reaches the coder.** Our best model's weights still oscillate at the end of QAT (5.4 % of codes flip per epoch). Freezing the 1.07 M codes that flipped twice, then one more epoch: −0.0018 bits/token (replicated with another data order; the same epoch without freezing is worse). Upstream's final low-learning-rate stage: −0.0017 (pre-registered; our prior said ≤ 0.0003). Stacked (`stk1`): −0.0025 bits/token. **Measured on 10 % of the stream with the real coder, only 0.51 of that reaches the archive** (not the usual 0.77): the gain sits on bytes the transformer finds hard, which the CPU models already cover. So `stk1` ≈ −74 KB vs `p2l2x20`, S ≈ 93,178,000 (extrapolated; full run queued). Averaging checkpoints and iterative freezing lose | docs/notes/40-fp32-finish.md |
| 2026-11-25 | **Better search in the transformer-state cache is a weak lever; a second cache is a strong one.** Exact offline replay of the cache (58 M lookups, identical to the engine): a perfect nearest-neighbour search would gain only −58 … −114 KB (today's search finds 31 % of the true neighbours); a compact index, other keys, learned neighbour weighting and lookup skipping all die. A second cache keyed on transformer layer 12 gives −91 … −186 KB, and at half size −82 … −167 KB for +1.06 GiB and ≈ +1 h, the best in-limit design. Spending the same memory on one bigger cache gives only −16 … −31 KB | docs/notes/43-cache-replay.md |
| 2026-11-25 | **The compressor's online fast-weight head cannot be improved this way.** A forgetting rate makes the head itself much better (−0.014 bits/token alone, −0.0013 in a two-way mix), yet the real coder gets 176 B *worse* on 10 % of the stream: the simple mixture proxy used so far does not predict coder bytes for this component. Training the transformer through the head looked like −0.0032 bits/token, but a plain run at twice the learning rate matches it; at the coder it is +1.1 KB worse. Lesson: check any coder-side replay against one real coder run before trusting it | docs/notes/47-fw-head.md |
| 2026-11-25 | **Spare run time has no buyer that pays.** Three independent ways of turning CPU hours into bits without more weights all buy ≤ 40 KB per hour, against ≈ 85 KB per hour the hours are worth: looping layers (slot 25), running the model over several views of the input (slot 53), and a doubled KDA state (slot 56: −0.001..−0.002 bits/token for +2.7 h, net +0.13..+0.18 MB). The model is limited by its weight bytes, not by compute. Also dead: gating a mixer by sign bits of the transformer state (+2..+7 KB at the coder) and sparse-wide MLPs (the AVX2 int4 kernel adds ≥ 4.1 h). Slots 49 and 56 closed | docs/notes/56-state-expansion.md, docs/notes/49-gln-sparse.md |
| 2026-11-26 | **`p2l2x20` is verified end to end.** The self-extracting archive (89,470,952 B) rebuilt enwik9 byte for byte (sha256 159b8535…) in 53.4 h on our node, peak RSS 9.78 GiB; with the 3,781,037 B compressor, S = 93,251,989, −136,967 B vs cmix-neif 2.0 | board/log.md |
| 2026-11-26 | **Two CPU-side changes from ex-girlfriend 2.0 fit inside the limits; the rest do not.** Measured with the real coder on 30 % of the stream: no BITLSTM reset −8.7 KB at no cost; a second transformer-state cache on layer 12 at half size −88 KB for +1.9–2.7 h (a floor; same memory as today). Wider cache search (−47 KB, +2 h) and the full-size second cache (over the 10 GiB clamp) die. A 25 MB round trip of the shipped pair decodes exactly. Ex-girlfriend 2.0 is Ryan Landay's (GPL-3.0); credited in the code. Slot 42 closed | docs/notes/42-eg2-port.md |
| 2026-11-25 | **Mixed precision does not survive quantisation-aware training.** Giving the embeddings, head and three attention layers finer weights (±15) keeps only 10–13 % of its full-precision gain after QAT; coarser ±3 weights on the five least sensitive MLP-down layers save 58 KB of weights in a 20-epoch run but cost +0.0025 bits/token, net −2.3 KB. The 10 % coder run measured how much of that loss reaches the coder: 0.746 (CI 0.717–0.778), confirming the 0.765 used for losses. 5-epoch screens overstated the byte saving 2×. Slot 46 closed | docs/notes/46-mixed-precision.md |
| 2026-11-25 | **Cheaper coding of the int4 weights: two of three ideas dead.** A change of basis per matrix (KLT/DCT) has no real gain: 80 % of the apparent gain is estimation noise, and the net is negative. Bits-back coding of near-tie codes fails outright: flipping codes the gradient says are free makes the model worse at every scale (even 15.6 k flips: +0.0005 bits/token instead of −0.0008), and telling the decoder which codes are near-ties would cost 1.89 MB. Trellis quantisation won that screen (rounding the untrained model directly) but lost once retrained: at equal bits/token it needs 0.14–0.24 bits per weight *more* than scalar, with odd levels refilling, the same failure as slot 23's lattice codes. Slot 48 closed | docs/notes/48-weight-coding.md |
| 2026-11-24 | **Removing whole layers or heads does not pay.** No layer, pair, MLP or head is cheap to remove (≥ 10× the break-even damage before retraining); the closest (layers 6–7) checked at full scale loses ≈ 0.37 MB | docs/notes/38-depth-prune.md |
| 2026-11-24 | **Deep literature review (343 papers, 193 read in full, six topics in parallel) confirms it and gives a programme.** The leader's recipe is at the published frontier on every axis (CM + in-sample transformer, int4 bits/weight, KDA/softmax hybrid, shipped vs online weights). About 15 untried pieces worth ≈ 0.05–0.3 MB each remain, mostly acting on different parts (end-of-QAT oscillation, the transformer-state cache, the online fast-weight head, sparse-wide MLPs, attention, weight coding). Reaching −0.8 MB needs most of them to land | [docs/notes/41-litreview/](docs/notes/41-litreview/README.md) |
| 2026-11-24 | **The literature has no single idea worth the ≈ 0.8 MB the award still needs.** Newer 4-bit training methods mostly help when training is short, activations have outliers, or below 3 bits; none applies here, and per stored bit the leader's quantiser is already at or past the best published results. Four cheap tests worth ≈ 0.1–0.3 MB each remain: upstream's final low-learning-rate stage (first), a lower learning rate for the quantised retraining, better gradient estimators for rounding, and a smaller memory footprint for the transformer-state cache (the one lever still yielding in competitors' entries). Even if all of them work and add up, they land just short of the award | docs/notes/39-literature.md |
| 2026-11-24 | **Predicting whole dictionary words instead of bytes does not pay.** One transformer row per dictionary code (with a small head for the bytes inside the code) can still give the coder exact byte probabilities, but at equal parameters it needs 1.2–1.4 % more bits per byte, and the gap grows with model size and training: ≈ 0.7 MB worse. Better first bytes (−2.8 %), much worse inner bytes (+13 %). Bigger vocabularies fail on table bytes alone (top 1,024 words: 0.37–0.58 MB of tables for 8.4 % fewer rows, and fewer rows only buy run time). CPU only, no GPU spent | docs/notes/34-tokenizer.md |
| 2026-11-24 | **A cheap predictor for expensive redesigns works, within limits.** Train the change at 1/40, 1/20 and 1/10 of the data (document samples of the real package), fit the gap against log model size and read it off at full size. Checked against five results we already had at full scale (widen, two prunes, shorter window, weight tying): right sign on all five, within ×2 on 4 of 5 with the pre-registered settings (a thin pass); at the full model's learning rate all five within ×2 (that variant was added after the first rung, so not pre-registered). Reading the largest rung alone under-predicts by 1.5–4×. A design costs ≈ 1 GPU-h to screen from a trained model, ≈ 40 GPU-h from scratch (2 seeds + control); from-scratch magnitudes are not calibrated (sign and order only). 55 GPU-h | docs/notes/33-scaling-ladder.md |
| 2026-11-23 | **Resizing the transformer does not reach the award.** The weights are paid twice, so a parameter must save ≈ 8 bits over the stream to pay. Matched retraining runs, each stopped by a pre-registered gate: MLP ×0.75 and ×0.5 lose more than they save at epoch 4 (+0.64, +1.51 MB; gaps still closing, so the true loss is smaller), ×1.5 gains a third of its cost at epoch 16 (+2.15 MB) and does not fit the run-time limit. A fit through the three puts the optimum at 0.9–1.0× today's width, worth 0 to −60 KB. The data is in-sample, so the loss has no useful floor of its own; the minimum that matters is S over size, and we are at or near it. The last long shot is closed too: resumed to epoch 16, the 0.5× gap stops closing at +0.071 bits/token (needed ≤ +0.062), ≈ +1.0 MB worse | board/log.md (slot 28), docs/notes/28-size-frontier.md |
| 2026-11-23 | **The compressor cannot usefully rebuild its weight copy from the data.** Gradients computed on 5 M tokens of enwik9 predict the quantised weights' low bits 52–53 % of the time; that saves 1–3 KB of the 3.4 MB copy, and the gain stops growing with more tokens (slot 31). Article order is also near its bound (slot 30) | docs/notes/30-*.md, docs/notes/31-condweights.md |
| 2026-11-18 | Widening the transformer's MLPs can be done exactly (no change in output), costs about 1.27 MB of score per +25 % width, and would need to cut cross-entropy by > 0.03 bits/token to pay; small-data pilots cannot size the effect | docs/notes/05-transformer-exchange-rate.md |

## What is next

1. **Bank the best candidates.** `p2l2x20` is verified end to end (**S = 93,251,989, −136,967 B**; round trip exact,
   Nov 26). `stk1` verified (S = 93,190,774, −198,182 B). The combined candidate (S = 93,101,006) decodes exactly; its run
   time is a low-confidence PASS (52.6 h projected, see the table). Nothing is submitted: these are steps toward the award, not entries.
2. **Fewer bits at the same size and bytes.** The size study closed the size axis, so the only large measured
   headroom left is the 0.07 bits/token (≈ 3 MB) between the quantised model and its full-precision parent. Longer
   retraining, better parents, trained step sizes, codebooks and lattice codes have all been tried and lose or tie;
   changing *what* the network computes at equal size (short convolutions in attention, gated attention: slot 32) helps a
   small replica learn faster but not further, worth ≈ 0 on a model already trained for ~700 epochs.
3. **Fresh explorers, round 3** (slots 51–58, started Nov 25): only ideas with a plausible ceiling ≥ 0.3 MB, each
   opened with a cheap test that can kill it. Closed so far: 51 (ternary/2-bit wide model), 52 (dictionary codes for
   the transformer, ≈ 0.1–0.3 MB), 53 (stream coverage, input-view ensembles), 54 (new context rows), 55 (spelled
   rare words: worse at every size), 56 (bigger KDA state paid with run time: ≈ 0 bits, +2.7 h), 57 (richer CPU prior fed to the transformer: net
   ≈ +220 KB), 58 (uncoded "pause" rows: worse in bits and +3.5 h), 61 (article head kept in attention reach: ≤ 0.27 MB even
   unlimited, by arithmetic), 62 (engine and coder compute the trained network exactly: ≤ 10 KB to recover), 60 (structured wide matrices at equal
   bytes behave like 0.72–0.76× the dense model), 59 (category lines moved up to the title: worse, more so at
   larger size), 63 (exact markup parse state fed to the network: no gain), 65 (context coding of the int4 codes: the container is
   within 2 % of its entropy floor), 67 (the size penalty is already priced at the S optimum; the network does not waste
   capacity on what PPMd predicts), 66 (a width change keeps ≈ 100 % of its gap through QAT, so shrinking stays
   closed). 69 (more attention heads bought with spare hours: gain shrinks with size, does not repay its bytes). 70 (no hidden slack in the time/RAM limits; a larger word dictionary ≤ 0.23 MB). 68 (longer training: its extra gain is mostly memorised detail
   that int4 rounding loses). 71 (smaller models trained from scratch only look better early; shrinking stays closed). 72 (a flatter full-precision model: it
   only shrinks the rounding loss by learning less), 73 (soft rounding inside QAT keeps ≤ 3 % of the rounding loss; a
   small free recipe add-on is being checked). 64 (per-layer MLP widths: retraining erases the layer differences within two epochs). 74 (numbers/URLs as units; learned cache keys: both below their lines). 75 (swapping KDA layers for window attention
   loses 4–5× its kill line). 76 (program bytes; cross-page list descriptions: ≤ 0.15 MB). 77 (an encoder without the weights, so they ship once: 32× past its line). 78 (correlated partner layers coded conditionally: ≤ 0.08 MB). 79 (intermediate-layer predictions as extra experts: ≈ 0). Round 4 (CPU only, from Dec 4): 82 (structure computable from the data: sorted lists, number series, infobox schema, a co-occurrence model for far-back rare words, all ≤ 0.14 MB; exact structure is used up at this bar). 84 (bits paid inside long repeats: a reference code cannot beat the coder where copies end; recall of spelled words ≈ 70 KB; already-seen material is nearly free, the bits go to novel material). 83 (cold start of the adaptive CPU stack: none, it is warm before the articles begin; no byte group where the transformer alone beats the mix). 85 (tricks from genome, delta and speech coding: a language-of-origin letter model for new names adds 0.00 KB to the coder). 87 (knowledge carried other than as weights, e.g. sending each page's new names as a sorted set first: the sets cost more than the coder pays for the words in context). 86 (stem + inflection units instead of one code per word form: worse in every arm, more so at larger size). Round 4 summary: six CPU-only slots, < 40 core-h in total, all negative for the same reason: material already seen is nearly free, and the bits sit in novel names, values and word choice, which only the transformer's training moves. 81 (product-key memory layers: per added parameter they lose to MLP width, 0.83× at the largest rung and falling with size). Slot 80 (main line): see item 5; 64–81 are asked to re-test the main line's load-bearing numbers. Two directions asked for by the project owner: use the run time
   differently (a second neural model, ensembles, buying hours by gating costly components) and rethink the split
   between preprocessing and the transformer. Earlier rounds: about 30 families retired, list in
   [the explorer prompt](harness/prompts/fresh-explorer.md).
4. **Combined candidate** (slot 50): `stk1` + no BITLSTM reset + half-size second cache on layer 12; S = 93,101,006 measured
   (predicted 93,081,000), round trip exact; run time projected at 52.6 h
   (PASS by the rule, but node noise leaves 45.7–61.7 h). Before any submission, time the final candidate decisively:
   control and candidate run in crossover on the same pinned cores (each core runs both, in both orders), or on an exclusive node. Cheap time margin if needed: a fresh PGO profile collected through the real
   `-e` path (slot 15: the shipped profile is worth ≈ 5 %, ≈ 2.5 h) and slot 08's bit-exact speculative batching (1.5–2 h).
5. **Recipe add-ons (slot 80, done):** Muon weight decay 0 in QAT plus slot 40's finish, with the combined candidate's CPU
   changes, compressed in full on Dec 7: S = 92,961,110 (−139,896 B vs the combined candidate; predicted −130 KB).
   Quant-Noise is retired (container +76 KB). Its run time projects to ≈ 52.1 h (slot 88), so ≈ 1.4 h of headroom under our
   rule and ≈ 2.4 h under the limit, central. Census incomes (slot 74, ≈ 25 KB, CPU only) are still unbundled.
6. **Screen redesigns with the ladder before paying for them** (slot 33): a change that needs a new transformer from
   scratch can now be sized for ≈ 40 GPU-h instead of ≈ 500, to sign and order of magnitude. The first candidate, the
   tokenizer, failed its CPU gate before any GPU (slot 34); no other redesign candidate is queued.
7. **Round 5 (slots 89–92, Dec 8): the transformer, all negative at the 0.3 MB bar.**
   * 89: the int4 gap is spread evenly (int4 ≈ 5 % worse than bf16 at every position, document and byte kind; 98 % of it on
     novel text). Across runs, loss falls on one straight line against container bytes (±15 grid included): the gap is
     capacity bought back at a near-constant price per byte. Row-scale refit with frozen codes: ≈ −43 KB (±50 %), 0 bytes,
     0 run time; run on the final container (1.34 GPU-h): strict −0.00024 bits/token (≈ −11 KB), below its −0.0005 kill line
     (bf16 scale rounding undoes most moves). Closed.
   * 90: full-precision corrections on frozen int4 codes (row/column scales, low-rank adapters, every weight free): ≤ 0.001
     bits/token. The int4 point is locally flat; K-FAC over-predicted by 10–100×, so check any second-order estimate on
     held-out documents.
   * 91: where QAT branches off the bf16 run and how hard it re-warms: ≤ 0.02 MB (QAT forgets its start: 32 % of codes survive).
   * 92: train/coder mismatch (none: same cuts, weights and masked rows) and dormant units (none: every MLP neuron fires on
     ≥ 1.8 % of rows): ≤ 1 KB.
   Together with slots 68 and 72: within today's compute and container bytes, the transformer has no 0.3 MB lever left.
8. **Round 6 (slots 93–95, Dec 8): redesigns, all below the 0.5 MB bar, all by arithmetic on measured numbers (0 jobs).**
   * 93: train instead of ship (a shipped teaching set, or online training in the decoder): from-scratch training needs 2–5
     epochs at ≥ 48 h each on one core (decoder has ≤ 28 h); online training costs +29 MB over the first epoch.
   * 94: ship a sample from a weight posterior (MIRACLE / bits-back): ideal ≤ 208 KB vs ≈ 340 KB coding overhead. By-product:
     **any redesign must give ≥ 1.07–1.10× effective parameters per container byte at equal engine time** (≤ 2.90–2.97
     bits/weight at today's quality vs 3.17). No measured design reaches it at equal run time.
   * 95: the encoder grows a smaller shipped model and writes it into the archive only (weights counted once): widened models
     need 100–190 M rows to pull ahead; the encoder has 15–30 M. +0.7…+2.7 MB.
   Every way to get a cheaper weight byte (code it better, pay once, replace it with run time, store more in it) is now closed
   at the 0.5 MB bar.
9. **Proposed, not started (Dec 11): a proper training-length scaling law before any big training run.** The only lever
   left is more training (slot 68: ≈ 0.2 MB per doubling of epochs, range 0.05–0.47 MB, ≈ 500 A100-h for the first
   doubling, less for each next one; reaching the award line would take ≈ 3 doublings ≈ 3,500 A100-h). That estimate is a
   straight line through 3 points per rung, stretched 3 doublings (128 → ≈ 1,000 epochs); the two rungs disagree at the far
   end (r 0.53 vs 0.31), which is most of the range. Plan (≈ 40–60 GPU-h):
   * train the ladder rungs (k40, k20, k10) to 512 epochs, and k40/k20 to 1,024, so the data reaches the real regime;
   * QAT at every octave (16 … 1,024) and measure the post-QAT loss, the quantity that matters;
   * 2 seeds for error bars;
   * fit a joint loss law in model size and epochs (start from the data-constrained form of Muennighoff et al. 2023);
   * validate by pre-registering a prediction for a held-out point (k10 at 512 epochs) before running it.
   Decision it settles: if the law gives ≥ 0.5 MB per doubling, ask the owner for a big run; if ≈ 0.2 MB, don't spend
   the ≈ 500 GPU-h. It also gives a yardstick for quantisers that keep more of what training adds (see slot 68's "what
   would reopen it"). Timing: k40 first (≈ 10 GPU-h) to build and debug the pipeline; the rest after ≈ Jan 3 (see Compute).

Honest expectation today: the best verified result (slot 80, −0.43 MB, round trip exact) is ≈ 46 % of the award margin;
0.51 MB is still missing. Nothing measured so far shows a path to the rest. Round 3 of fresh explorers (slots 51–72)
re-measured every load-bearing number we could doubt and all held; round 4 (slots 82–87) found the CPU side exhausted at
the 0.3 MB bar. The one large measured gap left is the int4 rounding loss (≈ 3.2 MB, growing with training length), which
every quantiser change so far has failed to recover after retraining. With ≈ 100 GPU-h per month, broad GPU screens are
no longer affordable; new ideas must first pass a CPU or arithmetic test. A decisive timing only matters for a candidate
that clears the award line, so it is deferred until one does.
10. **Idea swarm (slot 96, Dec 22): 72 new ideas, 36 triaged, none reaches the award.** One workflow of 35 agents
   (12 idea lenses, dedup against every slot, an estimate and a red team per idea, three judges); 0 jobs. Expected
   ≈ 60 KB from the short list, ≈ 150 KB if every central estimate holds. Short list: an H200 throughput check and a
   weight-nowcast check (0.2 GPU-h each; they price a training doubling), a missed exact symmetry in the KDA gates
   (CPU screen, then ≈ 7 GPU-h), one more frozen epoch + fp32 on the slot 80 model (6.4 GPU-h), and a CPU bank of
   measured crumbs (≈ 45 KB). Report: [docs/notes/96-idea-swarm/](docs/notes/96-idea-swarm/README.md). Started Dec 22 as
   slots 97–99. **98 (gate symmetry): closed on CPU, 0 GPU-h** — today's gate codes are sparse in their own basis and
   any gauge makes them dense, so it costs bytes (best +38 KB per copy); cutting gate rank to 32 costs 6× break-even.
   **97 (small savings): one banked** — a better entropy coder for the weights (rANS) saves **27,648 B** exactly
   (S 92,933,462 once a full run confirms it); removing unused code (≈ 0.25 KB), census incomes and PRL lose or tie.
   **99 (one more frozen epoch, then the fp32 epoch): passes, narrowly** — strict −0.00049 bits/token for +2.6 KB of
   container ⇒ ≈ −17 KB (−10 KB at the lower pass-through); 7 GPU-h. Together with 97: projected S ≈ 92.917 M, to be
   confirmed by one bundled full run.
11. **Idea swarm 2 (slot 100, Dec 23): 448 ideas from 20 starting points, each explored by 4 agents with fresh contexts;
   nothing reaches the award.** 201 agents, 0 jobs. Cheap items that stack: ≈ 100 KB if all hit their central
   estimate, ≈ 30–40 KB expected. The only award-scale lever is still more training compute. New, small finds: a
   possible run-time risk from the judge's disk speed (protects the margin we have), calendar day↔year pages coded
   twice, a silent 10,000-row cap in the first mixer layer, and the 61 % of bits that skip the mixers. Fresh
   contexts kept the yield flat across rounds (≈ 23 of 100 ideas reached deep triage each round). Report:
   [docs/notes/100-idea-swarm-2/](docs/notes/100-idea-swarm-2/README.md).
   First tests: the skip path is too small to matter (slot 104). Per-row activation scaling gains about 47 KB with no
   training (slot 106). Built into the compressor's engine it saves **≈ 48 KB for +0.12 h** (slot 107; ≈ 40 KB on the
   slot 99 model), and decodes exactly. The judge's disk is not a risk against
   the leader (slot 101): at the judge's 16 GiB memory limit our candidate misses the page cache only 2.8 % more often
   than cmix-neif 2.0. That costs about 0.01 h, against a 0.3 h kill line. The real exposure is the disk type: the
   leader was timed on local NVMe. Our submission should describe its paging and ask for the same. Flushing the first mixer
   layer's full row table at the start of article text loses about 38 KB, although the table really is full (slot 103). Spare
   run time has no buyer (slot 105): the best way to spend a freed hour returns about 15 KB, while an added hour costs
   69–85 KB. Freeing CPU time is therefore insurance for the time limit, not bytes. Calendar lines that
   appear on both a day page and a year page are worth at most 15–23 KB to exploit, under both kill lines (slot 102). A
   better error estimate for bits that skip the mixers saves about 6 KB at no time cost and joins the next full run
   (slot 108). **Bundle for the next full run:** rANS (97) + slot 99 model + engine min-scale (107) + skip-bit
   estimate (108) ⇒ projected S ≈ 92.87 M (≈ −90 KB vs today's best; the award line is 92,455,066), at ≈ 52.2 h.
12. **10 % swarm (slot 109, Dec 24): no route to 10 % found; odds ≈ 0.3 %.** 188 agents, 0 jobs: a shared factual
   brief, 29 starting points × 3 fresh-context rounds (backcasts from a 2029 winner, relax-and-restore, 8 broken
   assumptions, distant fields), 348 ideas → 109 merged → 32 deep-triaged with red team and steelman (25 refuted,
   8/8 steelmen conceded). Why: 80 % of the coded bytes are prose and links, mostly novel word choice; the CPU stack is
   within tens of KB of its bound; and the model is already at its S-optimal size because weights count twice. 10 %
   would need 3–5× the effective parameters per shipped byte (every measurement here says ≈ 1×), a ≥ 2.5× faster
   kernel and 2,000–3,500 A100-h. The one live question: do 2-bit/ternary models trained from scratch lose less
   than our warm-started int4 tests suggest? Cheap gates (mostly CPU, ≈ 40–60 GPU-h in total) answer it; if they
   fail by day 60–90 the route is closed on record and the budget goes to the 1 % award. Report:
   [docs/notes/109-ten-percent-swarm/](docs/notes/109-ten-percent-swarm/README.md).
   **Gates run the same day (slot 110, 0.2 core-h): 4 of 5 closed.** 2-bit/ternary kernels are only 1.3× faster per
   weight than today's int4 (needed 2.5×); no model size or bit-width clears even −0.5 MB at measured low-bit
   penalties; past small-scale gains kept only ≈ 15 % at full size; retrieval has ≈ 0.1 MB of bits to work on (needed
   4 MB). The wide low-bit route to 10 % is closed. What remains is an award-scale question at most: does a 2-bit
   model trained from scratch at today's size beat int4 (≈ 6–10 GPU-h, January).

## How the project is organised

* [docs/protocol.md](docs/protocol.md) — how experiments are run, measured and shared between agents.
* [board/scoreboard.tsv](board/scoreboard.tsv) — every measured result.
* [board/log.md](board/log.md) — findings as they happen, including negative results.
* [harness/](harness/) — container, Slurm jobs and scripts that produce the measurements.
* Branches: `main` is this page; `baseline/*` hold unmodified upstream trees; `exp/*` are experiments.

Large files (dataset, upstream clones, containers, run outputs) live outside git in
`/proj/assert-berzelius/users/x_andaf/hutter-prize-work/`.

## Compute

Jobs run on Berzelius. Until ≈ Dec 1 they used the Slurm accounts `berzelius-2026-259` and `berzelius-2026-167` (≈ 750
GPU-h per week); both have closed. Since Dec 4 they use the group allocation `berzelius-2026-371`, capped by the owner at
≈ 100 GPU-h per month. CPU core-hours count at 1/16 GPU-h; a full compression run pins one physical core (2 logical CPUs, ≈ 60 h on our nodes) and costs ≈ 7.5 GPU-h; runs before Dec 5
reserved 4 logical CPUs (≈ 15 GPU-h each). Model training uses A100 GPUs.
Usage is tracked in [docs/compute.md](docs/compute.md).

**Budget on Dec 11 (rolling 30 days, our jobs only):** ≈ 76 of ≈ 100 GPU-h used (51.9 GPU-h on GPUs + 382 CPU core-h ≈
23.9), so ≈ 24 left. Most of it (46.4) is slot 80's training on Dec 4, which leaves the window around Jan 3; ≈ 70 GPU-h
are free from then. The account as a whole is over its 2,000 h/month allocation because of other projects on it, so our
jobs may queue at lower priority.
