# Strategy

_Lead's working view, 2026-11-18. Facts are cited to [landscape.md](landscape.md) /
[community.md](community.md); everything else is judgement and is marked as such._

## The situation in five facts
1. Number to beat: **93,388,956** (cmix-neif 2.0). An award needs **S ≤ 92,455,066**. An unsubmitted
   fork (`cmix-neif-3.1`) *projects* 90,969,263 without a full run — unproven, but a timing risk.
2. S = 91.5 % coded payload + 8.0 % transformer weights (3,744,629 B, counted twice) + 0.5 % rest.
3. The pretrained transformer alone accounts for ~85.6 MB on the text; the whole classical stack
   around it (context models, mixers, SEMCACHE, BITLSTM) removes only ~2.7 MB more.
4. Known time→bytes conversions at run time are all in the range 50–150 KB per CPU-hour, and the
   baseline already uses 49.2 h of a ~54.5 h limit.
5. The baseline's authors spent ~2,000 RTX-5090-hours; a full training chain is ~700 A100-hours. Our
   allocation is a few thousand shared A100-hours per month with long queues. **GPU time is the
   scarce resource; experiments must be designed to be cheap and decisive.**

## Where the bytes could come from (judgement)
| # | lever | basis | plausible size | cost to test |
|---|---|---|---|---|
| A | Close the quantisation gap: full-precision model 1.3450 bits/token vs shipped 1.4051 (= 3.66 MB of transformer-alone code length) | published training records | 0.5–1.5 MB | QAT runs (expensive) |
| B | Re-tune the weight-size/accuracy trade (size-term strength, bit allocation, model shape): at the published operating point one more container byte buys ~1.2 payload bytes but costs 2 | beehive's matched experiment | 0.3–0.8 MB | QAT runs; some variants eval-only |
| C | Post-hoc lossy/lossless container recoding (what the 3.1 fork claims: 3.74 → 2.54 MB) | unverified competitor claim | 0–2 MB | **eval-only** |
| D | Give run time back to where it pays best (measured per-component KB/hour; early exit; fewer rows per word) | inferred, unmeasured | 0.3–1 MB | CPU-only measurement first |
| E | Cross-document context for the transformer (merge adjacent articles / carry state) | SEMCACHE's 0.77 % shows cross-article information is usable | 0–1 MB | **eval-only** first |
| F | Finish training properly (cooled parent, longer QAT) | beehive's curve still falling at epoch 1344 | 0.3–1 MB | expensive |

A realistic target if several of these land: **S ≈ 90–91 MB (2.5–3.5 % below cmix-neif 2.0)**.
Nothing here supports expecting more than that without a new idea; finding one is part of the job.

## Order of work
**Phase 1 — verifiers (now).** Nothing can be explored until results can be measured cheaply:
* L0: training package + trainer + strict evaluation reproducing the published 1.4051 bits/token for
  the shipped weights, and the published proxy `ΔS ≈ 0.93·ΔCE·N/8 + 2·ΔContainer`.
* L1: partial coder runs whose coded bytes at fixed stream offsets reproduce the published
  `doc/stream_rate.tsv` exactly for the unmodified build, plus a measured per-component time profile.
* L2/L3: full runs of the unmodified baseline (in progress) to calibrate our nodes against the
  contest time limit.

**Phase 2 — eval-only experiments** (levers C, E, parts of B): minutes of GPU each.

**Phase 3 — training experiments** (levers A, B, F), ranked by Phase-2 evidence, with short
equal-length schedules for comparison before any long run.

**Phase 4 — integration**: best weights + coder changes → L2 → L3 → submission package.

## Idea backlog (lead's judgement, unassessed; candidates for later slots)
* **Cycle-shared layers** — e.g. 8 distinct layers applied twice: same compute, half the transformer
  bytes (≈ −3.7 MB of S before any loss in accuracy). Published exchange rate suggests stored bits
  are worth ≈1.27 payload bits at the margin, so this only pays if sharing loses much less than
  halving the stored information would; needs a from-scratch (or distilled) training run to test.
* **Sparse-but-wider weights** — zeros are nearly free under the entropy coder; pays only if the
  inference kernel can skip them at close to dense speed (structured/block sparsity).
* **Early exit for easy rows** — many rows are near-deterministic (inside dictionary codes); letting
  them leave after a few layers frees CPU-hours for components with a known KB/hour rate. Needs
  training with exit heads; value bounded by slot 02's time profile.
* **Word-level units** — one transformer row per dictionary code instead of per byte (bound from
  slot 03).
* **Distillation as initialisation** — any architecture change needs retraining; distilling from the
  shipped model's logits may reach parity in far fewer epochs than the ~700 of the upstream chain.
* **Things that are paid for only once** — data in the archive payload and data only the compressor
  needs (article order, dictionary hints) count once, weights count twice. Anything the compressor
  can *derive from enwik9 within its time limit* and transmit in the payload is half price; nothing
  identified yet that is both cheap to fit and useful.

## Update 2026-11-18 evening — what the first measurements changed

Measured today (evidence in `board/log.md`, `docs/notes/0[1-3]-*.md`):

1. **Where the 49 hours go** (slot 02, perf on article text, scaled to the entry's 49.18 h): transformer
   **26.5 h** (int8×int4 matmuls 15.3, windowed attention 5.9, KDA 3.4), context-model bank 12.9 h
   (fxcm text model 12.2), fast-weight head 3.0, layer-0 mixers 2.2, SEMCACHE 1.4, PPMd 1.0, BITLSTM 0.9.
   The landscape document's inferred split (transformer ~16–18 h) was wrong.
2. **What run-time components buy** (slot 02, preliminary, early text only): SEMCACHE ~530 KB/h,
   BITLSTM 620–1,360 KB/h, fast-weight head 130–220 KB/h, the fxcm text model 130–190 KB/h (≈1.6–2.3 MB
   for ≈12 h). Everything except BITLSTM and SEMCACHE sits near 150 KB per CPU-hour.
3. **Post-hoc shrinking of the weights does not pay** (L0 screen, job 18345876, partial): every lossy
   variant measured so far costs several times its container saving (best: snapping 37 % of rows, net
   ≈ +0.96 MB of S). The competitor fork's claimed −2.4 MB rests on exactly this kind of change and was
   never measured end to end; on our evaluation its weight-space error matches candidates that collapse.
4. **GPU cost** (A100-40GB, full package): bf16 0.48, QAT 0.86, fp32 3.67 GPU-h per epoch; strict eval
   ≈ 1.4 GPU-h. Upstream's chain ≈ 430 GPU-h.

Consequences (judgement):
* Lever C is closed. All weight-side gains must come from **training** (levers A, B, F).
* The transformer is the bottleneck in *time* as well as in bytes. A bigger model must be paid for with
  hours, and the cheapest hours to reclaim are in the context-model bank (~150 KB/h). The decisive unknown
  is **the transformer's own exchange rate: bytes saved per extra CPU-hour of model.** If it is well
  above ~150 KB/h, rebalancing pays; if not, the current balance is near optimal.
* Cheap way to measure it without training from scratch: **function-preserving growth** — widen the MLPs
  (e.g. 1024 → 1280/1536 units, new units initialised to contribute zero) or add layers initialised as
  identity, fine-tune for the same number of bf16 epochs as a control fine-tune of the unchanged model
  (the train-a recovery run serves as that control), and compare in-sample CE. The MLPs hold 67 % of the
  bytes and most of the matmul time, so this measures the relevant trade directly. Planned as slot 05
  once the recovery run's curve shows how many epochs a fine-tune needs.
* The reverse direction is equally informative and cheaper at inference: remove MLP units by Fisher
  saliency *and fine-tune* (the post-hoc row-removal candidates c09–c12 give the no-training end).

## Update 2026-11-19 morning — the parent exists; time is cheaper than bytes

Measured since the last update (evidence: `board/log.md`, notes 04–06):

1. **Our full-precision parent reaches 1.3477 bits/token** after 60 bf16 epochs (~36 GPU-h) from the de-quantized
   shipped weights. Upstream quantised an *un-cooled* model at 1.3774 (slot 04, from upstream's records), so
   about half of the 0.060 "quantisation gap" was the starting point, not quantisation. Projection, unmeasured:
   QAT from our parent at upstream's QAT loss would give ≈ −0.029 bits/token ≈ **−1.6 MB of S** — on its own enough
   for the 1 % threshold. Slot 04's four matched QAT arms measure this.
2. **The activation quantisation costs nothing** on the shipped weights (turning it off makes them worse); the
   wide-grid idea (H1) looks weak and would need engine work.
3. **CPU side (slot 06): nothing pays for more time at the margin** (best 52 KB/h). But **fxcm in article text is
   cheap to remove: −13 h for +1.06 MB (82–85 KB/h)**, and frees 1–3 GB of RAM. With the ~5 h slack, **~18 h of run
   time can be bought for the transformer at ~85 KB/h**.
4. **Weights are expensive** (slot 05): +256 MLP units cost ~1.27 MB of S in bytes before any time cost.

Consequences (judgement):
* The best use of freed time is transformer compute that adds **no weight bytes**: online adaptation during coding
  (dynamic evaluation; slot 07, started), layer re-use (cycle-shared / repeated layers), or more attention context.
* Memory freed by fxcm can go to a larger SEMCACHE ring (slot 06's follow-up; its gain only shows after the ring wraps).
* Order: (1) QAT arms → best deployable weights; (2) slot 07's ΔCE-per-hour for test-time training; (3) if (2) beats
  ~85 KB/h, an fxcm-lite + adaptation build measured with L1, then L2/L3.
