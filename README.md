# Hutter Prize attempt

Goal: take the top of the [Hutter Prize](http://prize.hutter1.net/) leaderboard (lossless
compression of `enwik9`, the first 10⁹ bytes of English Wikipedia) by a significant margin.

This page is the human-readable status of the project. It is updated as results come in;
everything stated as a result here has been measured, and the evidence is linked.

_Last updated: 2026-11-18_

## Where we stand

| | S = compressor + archive (bytes) | status |
|---|---:|---|
| Official awarded record (fx2-cmix-transformer, Jul 2026) | 100,424,672 | what the prize page shows |
| **Best pending valid entry (cmix-neif 2.0, 30 Oct 2026)** | **93,388,956** | **the real number to beat** |
| Minimum for an award if that entry is accepted (−1 %) | 92,455,066 | |
| **Our best verified result** | — | nothing yet: baseline reproduction in progress |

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
| Full training package (~7 h CPU, ~210 GB) | input for all transformer work | queued/running (job 18344531) |
| Slot 01 — trainer bring-up | reproduce the published 1.4051 bits/token for the shipped weights; then every weight change can be scored in minutes | agent working; GPU slots queued |
| Slot 02 — partial-run harness and time profile | exact coded-size checkpoints from short runs; first *measured* breakdown of where the 49 hours go | agent working |
| Slot 03 — anatomy of the weights and the stream | where the 3.7 MB of weights sit; whether a competitor's claimed 1.2 MB container saving is real; bounds for two structural ideas | agent working |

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
