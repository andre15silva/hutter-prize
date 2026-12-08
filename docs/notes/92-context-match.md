# Slot 92 (fresh explorer, round 5, theme: training recipe): train/coder match and dormant units

_2026-12-08. Code: branch `exp/92-dormant-units` (worktree `$HP_WORK/wt/92`), `harness/explore92/`. Runs: `$HP_WORK/runs/92/`.
CPU only: jobs 18650439 / 18650440 (4 cores, 6 min each) plus a login-node smoke test; ≈ 1 core-hour in all. No GPU._

## Families considered (written before reading the main line)
Bar: 0.0065 bits/token ≈ 0.3 MB. Slot 68 prices a doubling of training compute at ≈ 0.2 MB, so a pure efficiency trick
must be worth more than ~3× compute. Only a mismatch between what training optimises and what the coder pays could clear it.

| # | family | ceiling on paper | outcome |
|---|---|---|---|
| 1 (claimed) | train/coder context and loss-weight mismatch (windows, resets, KDA state, unscored rows, loss weighting, stream identity) | 0.2–0.5 MB if a mismatch existed | **dead by reading** (§1) |
| 2 | dormant MLP units left by the lineage (ReDo-style recycling at QAT start) | ≈ 0.3 KB of S per recovered paid neuron; 0.3 MB needs ≥ ~1,000 | **measured, dead** (§2) |
| 3 | share of the schedule run int4-aware (QAT branch point) | part of the 3.2 MB gap | taken by slot 91 (dead there, ≤ 0.02 MB) |
| 4 | latent-weight averaging at the end of QAT | 45–135 KB | closed by slot 40 (+65…+124 KB) |
| 5 | importance sampling / batch-size or step retune | efficiency only | capped by slot 68; lit review 41 (c) |
| 6 | coder-paid loss weights | 0.05–0.25 MB | closed by slots 09 / 67 (capacity already sits on CPU-hard rows) |
| 7 | size-term rate model vs the NP2 coder's real marginal costs | second order | dead by reading: C1 is a pooled order-0 code entropy and NP2 is within ≈ 2 % of that floor (slot 65) |

## 1. Train/coder match: nothing is mismatched (read, no job)
* Loss: `pysrc/model.py` returns the **sum** of per-token CE over `loss_mask`; `pysrc/train.py` accumulates micro-batches
  and divides only by the constant accumulation count. Every scored token weighs 1, as in the coder.
* Context: whole documents as varlen sequences, the only cut is the coder's own 2^17-row cut (slot 55); KDA state, conv
  and windowed attention reset at the same boundaries.
* Coverage: each epoch is a permutation of all 172,458 documents (seed-0 `default_rng`, regenerated identically at every
  launch); only the trailing incomplete optimizer batch (≈ 0.1 % of an epoch, different documents each epoch) is dropped.
* Unscored rows (`2_package/mk_pkgdump.py`, `dumpv2.zielspalten`): first row of each document, inserted rows, 20 piece
  cuts: exactly the rows the coder never asks the transformer to predict. Priors are the coder's PPMd rows
  (`prior0_check.py`).
* Numerics: master weights fp32 in every phase (`tft/config.py` `weight_dtype=torch.float32`), so no bf16 update loss;
  slot 62 measured the end-to-end trainer-vs-coder gap at ≤ 2e-4 bits/token.

## 2. Dormant MLP units: none (measured)
`dormant92.py` runs slot 31's CPU forward (`cpu31.py`) of the strict int4 b80w_fin (current best, fake-quant weights +
int8 activations) and of the bf16 parent2 (all quantizers bypassed) over the same 120 in-sample documents (≤ 16,384
rows each, 265,722 scored positions; 1.43331 / 1.36657 bits/token, gap 0.0667 as on the full package). Per ReLU² neuron
of all 16 × 1024: firing share, ReDo score = E[a_j]·‖W_down[:, j]‖ / layer mean, then CE with flagged neurons' down
columns zeroed.

| model | never fire | fire < 1 % | min / 1st-pct firing share | score < 0.01 / 0.03 / 0.1 | ablating score < 0.1 |
|---|---:|---:|---|---|---|
| b80w_fin (int4) | 0 | 0 | 1.8 % / 4.0 % | 0 / 0 / 1 | −0.000024 bits/token (1 neuron) |
| parent2 (bf16) | 0 | 0 | 1.9 % / 4.2 % | 0 / 0 / 2 | +0.000055 (2 neurons) |

Median firing share per layer 6 % (layer 10) to 26 % (layer 7); only 0.55 % of neurons score below 0.25 of their layer's
mean. **Every one of the 16,384 MLP neurons is in use, in the parent and in the int4 model.** Pre-registered kill line
(≥ 1,000 live neurons with score < 0.1) missed by three orders of magnitude: recycling has nothing to recycle (≤ 1 KB).
Evidence: `runs/92/dorm-{fin,parent}.{json,npz}`, `runs/92/dorm-hp92-*.out`.

## Reading for the theme
Training already optimises exactly the quantity the coder pays (per-token in-sample CE of the deployed numerics, same
context, same rows), the network has no idle units, and the remaining levers are priced elsewhere: compute (slot 68,
≈ 0.2 MB per doubling), the parent (taxed by QAT), the QAT schedule (slot 91, ≤ 0.02 MB), and the int4 capacity itself
(slot 72: the gap is the price of the bits). I found no training-recipe family with a plausible 0.3 MB ceiling.

## What I would try next (all below the bar on paper; no GPU request)
* A different optimizer for the QAT phase (lit review 41, training idea 2: Shampoo, or Shampoo on QK/embeddings with
  Muon on VO/FFN): the only untested optimizer-level recipe change; realistic 0–0.15 MB. Two 5-epoch arms ≈ 12 GPU-h.
* A λ schedule inside QAT (strong early, weaker late): λ's optimum is shallow (±30 % ≈ 60–90 KB), so ≤ ~0.1 MB.
