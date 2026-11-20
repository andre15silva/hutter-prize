# Hutter Prize attempt

Goal: take the top of the [Hutter Prize](http://prize.hutter1.net/) leaderboard (lossless
compression of `enwik9`, the first 10⁹ bytes of English Wikipedia) by a significant margin.

This page is the human-readable status of the project. It is updated as results come in;
everything stated as a result here has been measured, and the evidence is linked.

_Last updated: 2026-11-19_

## Where we stand

| | S = compressor + archive (bytes) | status |
|---|---:|---|
| Official awarded record (fx2-cmix-transformer, Jul 2026) | 100,424,672 | what the prize page shows |
| **Best pending valid entry (cmix-neif 2.0, 30 Oct 2026)** | **93,388,956** | **the real number to beat** |
| Minimum for an award if that entry is accepted (−1 %) | 92,455,066 | |
| **Our best verified result** | — | nothing yet: the baseline reproduces exactly so far; full-length runs finish ~2026-11-20 |

### Every attempt so far

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/progress-dark.svg">
  <img src="docs/img/progress-light.svg" alt="Scatter plot of every attempt over time: bytes of S saved versus cmix-neif 2.0. All 33 attempts so far are at or below zero; the best are within a few KB of the baseline; none reaches the award threshold at +0.93 MB." width="880">
</picture>

Each dot is one attempt, placed by when its result came in. Height is the bytes of score it would save against
the current best entry (a measured proxy, not a full compression run). Above the dashed line would win the prize.
**No attempt beats the baseline yet.** The closest are tiny compressor tweaks a few KB short. Retraining is the
most promising direction: the five-epoch runs were cut short while still improving, and longer runs are in
progress. Data: [board/attempts.tsv](board/attempts.tsv). Chart: `python3 harness/analysis/plot_progress.py`.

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
| Full decompression of the published archive (~2 days, 1 core) | confirms the baseline round-trips here; calibrates our CPU nodes against the contest time limit | running since 2026-11-18 (job 18344295) |
| Full compression with our build (~2 days, 1 core) | must reproduce the 89,346,392-byte archive | running since 2026-11-18 (job 18344421) |
| Quantisation-aware retraining, long runs | the 5-epoch runs stopped while still improving | 20 epochs reach the shipped quality but do not beat it: best is a tie (+11 KB at λ×2; at matched bytes 0.0005 bits/token behind shipped). 40 epochs add nothing (−54 KB). Restarting from the shipped weights loses 51–200 KB. A better parent now matches upstream's (1.34495 bits/token); its QAT run is going. Next bet: let the size penalty train the per-row scales too (post-training screen: +0.07–0.16 bits/token). First attempt collapsed from a gradient-scale bug (47 GPU-h lost); fixed runs started 2026-11-20 11:00Z |
| Fresh explorers (slots 08–11): new agents started without the main line's reasoning, each on a structurally different idea ([protocol §6](docs/protocol.md)) | the active lines had all converged on tuning one design | 12 families measured, all negative or under 30 KB (weight tying −1.06 MB, n-gram memory −2.0 MB, markup gating −0.92 MB, metadata model −0.1 MB, ...). Active: 09 article order, 10 dropping inserted context rows, 11 larger final-stage mixing nets |
| Slot 02: partial-run harness, time profile, bytes bought per CPU-hour | tells us which parts of the compressor are worth their run time | final ledger being written |
| Slot 04: the quantisation gap (shipped model 1.4051 vs full precision ~1.345 bits/token, ≈ 3.7 MB) | biggest single lever; first: where the gap lives (weights or activations) | agent working |
| Slot 05: is a bigger or smaller transformer worth its run time? | measured prices; small-data pilots done, full-data test deferred | pilots done; see below |
| Slot 06: spend the ~5 h of unused run time where it buys most (CPU side) | the entry uses 49.2 of ~54.5 allowed hours | agent working |

## Results so far

| date | finding | evidence |
|---|---|---|
| 2026-11-18 | **Our build of cmix-neif 2.0 is byte-identical to the published compressor** | board/log.md |
| 2026-11-18 | Our transformer training data and evaluator **reproduce upstream exactly on the full data** (1.4050719 bits/token vs 1.40507; same 487,298,491 positions) | board/scoreboard.tsv `L0-full-shipped-strict` |
| 2026-11-18 | Where the 49 h of run time go: transformer 26.5 h, text context models 12.9 h, rest ≈ 10 h | docs/notes/02-l1-harness.md |
| 2026-11-18 | **Shrinking the shipped weights after training does not pay**: all 16 variants tested lose more than they save | docs/notes/03-weights-stream-anatomy.md |
| 2026-11-19 | **Our own full-precision transformer: 1.3477 bits/token** after a 60-epoch fine-tune (~36 GPU-h) from the shipped weights — 0.030 better than the model upstream actually quantised (1.3774) and 0.003 from upstream's best (1.3450, ~430 GPU-h chain) | board/scoreboard.tsv `L0-full-recovery60` |
| 2026-11-18 | A competitor fork's claimed 90.97 MB is not credible: its weights score 2.29 vs 1.28 bits/token on our evaluator | board/log.md |
| 2026-11-18 | Widening the transformer's MLPs can be done exactly (no change in output), costs about 1.27 MB of score per +25 % width, and would need to cut cross-entropy by > 0.03 bits/token to pay; small-data pilots cannot size the effect | docs/notes/05-transformer-exchange-rate.md |

## What is next

See [docs/strategy.md](docs/strategy.md) for the reasoning. In short:

1. **Eval-only experiments** (minutes of GPU each): post-hoc shrinking of the weight container,
   cross-document context for the transformer.
2. **Training experiments**, ranked by what step 1 shows: closing the gap between the full-precision
   and the shipped quantised model (worth up to ~3.7 MB), re-tuning the size/accuracy trade of the
   weights (they are paid for twice).
3. **Run-time rebalancing** once the measured time profile exists.
4. Integration, full-length verification, submission package.

Honest expectation today: several of these landing together would give **S ≈ 90–91 MB, i.e. 2.5–3.5 %
below the current best entry**. Nothing measured so far supports promising more than that.

## How the project is organised

* [docs/protocol.md](docs/protocol.md) — how experiments are run, measured and shared between agents.
* [board/scoreboard.tsv](board/scoreboard.tsv) — every measured result.
* [board/log.md](board/log.md) — findings as they happen, including negative results.
* [harness/](harness/) — container, Slurm jobs and scripts that produce the measurements.
* Branches: `main` is this page; `baseline/*` hold unmodified upstream trees; `exp/*` are experiments.

Large files (dataset, upstream clones, containers, run outputs) live outside git in
`/proj/assert-berzelius/users/x_andaf/hutter-prize-work/`.

## Compute

Jobs run on Berzelius under Slurm accounts `berzelius-2026-259` (better queue priority) and `berzelius-2026-167`. Full-length compression runs use the
CPU partition (4 cores for ~50 h ≈ 12.5 GPU-hour equivalents each). Model training uses A100 GPUs.
Usage is tracked in [docs/compute.md](docs/compute.md).
