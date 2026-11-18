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
