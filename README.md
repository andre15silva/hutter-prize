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
| 2026-11-18 | Read the rules, the leaderboard, and the benchmark page | Target identified: 93,388,956, not 100,424,672 |
| 2026-11-18 | Fetched `enwik9` and the six frontier source trees | `enwik9` and the published cmix-neif 2.0 binaries verified by sha256 |
| 2026-11-18 | Build environment (Apptainer, upstream's pinned toolchain) | all 33 build-relevant packages match upstream's pinned versions |
| 2026-11-18 | Measurement harness for rule-faithful full runs | written; first runs being launched |

## In progress

* **Reproduce the baseline end to end** on this cluster: build cmix-neif 2.0 from source, compress
  `enwik9` (expect an 89,346,392-byte archive), decompress, check bit-exactness, and learn how our
  nodes' speed relates to the contest's time limit. Each direction takes about two days on one core.
* **Technical survey** of the frontier entries ([docs/landscape.md](docs/landscape.md)) and of the
  contest's current state and practical rules ([docs/community.md](docs/community.md)).

## What is next

1. Reproduce the transformer training pipeline (data dump → GPU training → quantised weight
   container) so that model changes can be scored in minutes instead of days.
2. Calibrate cheap proxy measurements against full runs ([docs/protocol.md](docs/protocol.md)).
3. Open parallel lines of attack, one per agent, coordinated through a shared scoreboard and an
   append-only log ([board/](board/)).

## How the project is organised

* [docs/protocol.md](docs/protocol.md) — how experiments are run, measured and shared between agents.
* [board/scoreboard.tsv](board/scoreboard.tsv) — every measured result.
* [board/log.md](board/log.md) — findings as they happen, including negative results.
* [harness/](harness/) — container, Slurm jobs and scripts that produce the measurements.
* Branches: `main` is this page; `baseline/*` hold unmodified upstream trees; `exp/*` are experiments.

Large files (dataset, upstream clones, containers, run outputs) live outside git in
`/proj/assert-berzelius/users/x_andaf/hutter-prize-work/`.

## Compute

Jobs run on Berzelius under Slurm account `berzelius-2026-167`. Full-length compression runs use the
CPU partition (4 cores for ~50 h ≈ 12.5 GPU-hour equivalents each). Model training uses A100 GPUs.
Usage is tracked in [docs/compute.md](docs/compute.md).
