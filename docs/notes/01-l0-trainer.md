# Slot 01 — L0 verifier: trainer bring-up and strict evaluation

_Status 2026-11-18. Code: branch `exp/01-l0-trainer` (worktree `$HP_WORK/wt/01-l0`), directory `harness/gpu/`.
Every number below names the job that produced it; "not measured" means exactly that._

## 1. What exists

| thing | where | made by |
|---|---|---|
| training tree (`TFT_TREE`) | `$HP_WORK/train/tree` | `harness/gpu/assemble_tree.sh` (upstream `tf/tree_upstream` + `tf/tree_overlay` + `patch_paket11.py`) |
| upstream training scripts, executed configs, exporters (plain copies) | `$HP_WORK/train/3_train`, `$HP_WORK/train/2_package` | same |
| states of the shipped weights | `$HP_WORK/train/state/neif2-shipped/` (`strict.tch`, `warm_bf16.tch`, `qrow.npz`, `conv.json`) | `harness/gpu/convert_weights.sh` (job 18344525) |
| probe package "C40" (PREFIX=40000000) | `$HP_WORK/pkg/neif2-c40/` | `harness/slurm/build_package.sbatch` (job 18344582) |
| full package | `$HP_WORK/pkg/neif2-full/` | lead's job 18344531 |
| bring-up results | `$HP_WORK/runs/l0-bringup/<job>/`, `summary-<job>.json` | `harness/gpu/bringup.sh` |
| 24 h slot results | `$HP_WORK/runs/l0-train-a/` (`recovery/` = the resumable bf16 run, `curve.tsv`, `ACCEPTANCE_*.json`) | `harness/gpu/train-a.sh` |

The tree content hash (`cf27a60a04b311b8…`, `$HP_WORK/train/TREE_SHA256`) equals the hash upstream's
`build_package.sh` prints for its own assembly of the same clone (jobs 18344485, 18344582).

## 2. How to run things

All GPU scripts are meant to run *inside* a GPU job; none of them submits anything.

```bash
source harness/gpu/train_env.sh            # HP_TRAIN, TFT_TREE, HP_T3, HP_PY, baseline constants, hp_train_env()

# a weight set -> trainer states (CPU, ~1 min, 1.5 GB): NP2 / NP / v3-v5 container or decoded raw tensors
bash harness/gpu/convert_weights.sh <container|raw> <out dir> [--warm]

# decode a container to raw tensors (the form to modify), and pack raw tensors back (exact container bytes)
$HP_PY -I $HP_T3/export/np2/np2_container.py read <container> <out.raw>          # ~40 s
$HP_PY harness/gpu/pack_raw.py <in.raw> <out.np2.c5>                              # ~3 min, 1 core

# the L0 score of a weight set (inside a GPU job)
NGPU=1 bash harness/gpu/eval_container.sh <container|raw|.tch> <package dir or $HP_WORK/pkg/TAG> <out dir>
#   -> <out dir>/eval.json and a line  "L0 bits_per_tok=… n_scored=… container_bytes=… dS_proxy=…"
#   raw file: CONTAINER_BYTES=<n> or EVAL_PACK=1 (packs it first); full package: EVAL_STAGE=copy EVAL_LOCAL=/scratch/local/…

# flat package directory for the trainer (node-local copy or links)
bash harness/gpu/stage_pkg.sh $HP_WORK/pkg/<TAG> <dir> [copy|link]

# bind a late-bound GPU slot (launcher snapshots harness/gpu into the run directory)
bash harness/gpu/bind.sh bringup bringup.sh l0-bringup
bash harness/gpu/bind.sh train-a train-a.sh l0-train-a
```

`eval_container.sh` runs upstream's `rx3a.py` with `chain/00_start_arch.json` + `window_size: 2048`,
`phase: fp32`, `epochs: 0`: the model with int4 weight rows and int8 activations in fp32 arithmetic, the
same code path that produced the published 1.4051 (`chain/07_fp32.json` ends with this evaluation).
Proxy: `dS ≈ 0.93 · dCE · 487,298,491 / 8 + 2 · dContainer`; the baseline CE is our own measurement of the
shipped container on the same package (`$HP_WORK/train/baselines/<n_tokens>.json`, written the first time the
shipped container is evaluated on a package), with the published value as the fallback on the full package.

## 3. Deviations from upstream's recipe (complete list)

| # | what | why | effect on numbers |
|---|---|---|---|
| 1 | Tree and script copies are made with `cp -r`, not `cp -a` | `cp -a` from `/proj` (NFSv4 ACLs) fails with coreutils ≥ 9 | none (content hash equals upstream's) |
| 2 | The container reader of `container_to_tch.py` is replaced at run time (`weights_to_tch.py`) | upstream's script reads v3–v5 only; the shipped container is NP2 | none: same tensors (`np2_container.read_container`), upstream's integer check passes 155/155 |
| 3 | Evaluation config = `chain/00_start_arch.json` + `overrides.window_size = 2048`, no `mixed` file | 00_start_arch has no window key (geometry default is 2048 anyway); the per-row ranges are not needed when the weights already are `q · scale` | none (the quantizer returns the stored integers; checked by the integer check) |
| 4 | Package directory is assembled by `stage_pkg.sh` from `pkg/` + `priors/` | our build job stores them separately; upstream's hosts held one directory in `/dev/shm` | none |
| 5 | Data on node-local NVMe + page cache instead of `/dev/shm` | tmpfs is unreclaimable memory in the job's cgroup; see `train-a.sh` header | none |
| 6 | `CC=/usr/bin/gcc`, triton/inductor caches on node-local disk, own master port per job | cluster hygiene | none |
| 7 | Timing runs of the bring-up: start from the shipped weights, fresh optimizer moments, `stop_step`, state saving off, `scale_steps` 8 (QAT) | timing only | timing runs are not training results |
| 8 | Recovery run (`train-a.sh`): `chain/01_b1_bf16.json` with `init` = de-quantized **cmix-neif 2.0** weights (upstream's b1 started from beehive's), `epochs` = what fits the slot, `eval_epochs` set, `keep_every` 10 | the task of the slot | this is a new run, not a reproduction of b1 |
| 9 | `container_to_tch.py` options `--wiederbelebe` / `--sentinel-null` are NOT used for the shipped container | no neuron was pruned in 2.0 (0 re-inserted) and the form of the stream did not change | none |

Environment variables of the training hosts are taken verbatim from upstream's `reproduce.sh`
(`harness/gpu/train_env.sh: hp_train_env`), including micro-batch 131,072 and optimizer batch 1,048,576.

## 4. Things in upstream's pipeline that are fragile or wrong

1. **`cp -a` across file systems** (`build_dump_tools.sh`, `build_package.sh`): fails on NFSv4 sources with
   coreutils 9 ("preserving permissions: Operation not supported"); killed package jobs 18344460/18344461 after 5 s.
2. **`container_to_tch.py` cannot read the container the entry ships** (NP2). Its docstring says v3/v4/v5; the README
   presents it as the way back from a container. Worked around without touching it (section 3, #2).
3. **`dump_check.py` probe rule**: "a stream that ends with a page anchor has no row for its last byte" is false when the
   last page is a redirect page (merged redirect run). Every `PREFIX` below ≈ 21.7 MB of the canonical stream ends
   inside the redirect block and fails with exit 5 (job 18344485). `PREFIX=40000000` is the only probe upstream verified.
4. **The published 1.4051 is not the score of the shipped container.** It is the evaluation of the fp32 checkpoint
   *before* export; the container additionally has bf16-rounded raw tensors, zeroed collapsed rows and zeroed dead KDA
   key dimensions (28 dims, re-derived by our repack), and NP2 reorders neurons. Upstream gives no evaluation of the
   container itself; ours (train-a stage 1) is the first. Expect agreement to ~1e-4, not bit equality.
5. **Full-stream dump and priors were never rerun with the published patch tools** (`1_dump/README.md` section 6); only
   the 40 MB probe was compared byte for byte. The published sha256 of the full package are therefore the real test of
   our full build.
6. **No CPU path**: the KDA layers and the attention residuals are triton kernels of `fla`, the fp32 phase compiles
   `flex_attention` at run time. A GPU node without a C compiler cannot even evaluate.
7. **Run directories are single-use**: the pysrc logger asserts that `log.jsonl` does not exist (rx3a.py training),
   rx7q/rx7r refuse a cold start in a directory with remnants. Scripts here always use a fresh directory per job, except
   the deliberately persistent `runs/l0-train-a/recovery`.
8. **Mixed precision in 2.0 is practically a no-op**: by max |q| per row the shipped container has 101 all-zero rows
   (scale 0), 4 rows within ±3 and 39,250 rows using ±7 (job 18344525, `conv.json`). The Fisher allocation gave
   2 bits to 0.25 % of 39,355 rows = 99 rows; *inference* (the allocation file is not published): those are the
   dead rows, so the allocation changes almost nothing about the live weights.
9. `torch.distributed.run` uses one fixed master port (30731) in `reproduce.sh`: two jobs on one node would collide.

## 5. Reference points from upstream's own records (RTX 5090, not our measurements)

Computed from `training/tf/3_train/chain/results/*.json` (`train_s_last_section`, `train_s`, `eval_s`); one epoch of
the full package = 544.7 optimizer steps = 4,357 micro-batches of 131,072 positions (step 17,429 at epoch 32).

| stage | cards | wall per epoch | card-hours per epoch | micro-batches/s per card |
|---|---:|---:|---:|---:|
| b1, bf16 compiled | 4 | 266.7 s | 0.296 | 4.08 |
| b2, bf16 compiled | 8 | 218.2 s | 0.485 | 2.50 |
| b3, bf16 compiled (epochs 30–400) | 8 | 167.6 s | 0.372 | 3.25 |
| QAT (fake-quant, size term, checkpointing) | 8 | 456.6 s | 1.015 | 1.19 |
| fp32 | 8 | 1,043.6 s | 2.319 | 0.52 |
| strict evaluation (fp32, no gradients) | 8 | 185.7 s once | 0.413 per evaluation | — |

Note the spread between b1/b2/b3 at identical work per epoch (0.30 → 0.49 → 0.37 card-hours): on upstream's hosts
8 cards were clearly less efficient per card than 4 (data loading or host contention); b1 is the cleanest reference.

## 6. Where the data lives during a GPU job (decision for the 4-GPU slot)

Package = 203.0 GB of priors (`ppmd-probs.float16`, 416 B per token, read through `np.memmap` with fancy indexing:
54.5 MB per micro-batch, every byte once per epoch per job) + 6.5 GB of rows + 0.5 GB of tokens.

* **Chosen: copy to `/scratch/local` (node-local NVMe, 14 TB) and let the page cache hold it.** A 4-GPU job has a
  4 × 128 GB = 512 GB memory cgroup; the 210 GB end up in the page cache after the first pass (the background
  sha256 pass of `train-a.sh` does that within minutes), are reclaimable, and cannot get the job OOM-killed.
* Rejected: `/dev/shm` (upstream's choice on their hosts). The same 210 GB would be *unreclaimable* shmem inside
  the cgroup; with 4 ranks, compile workers and pinned buffers the margin is still large, but there is no benefit over
  the page cache and one failure mode more.
* Rejected: reading from `/proj` (NFS) directly: every job would depend on shared-file-system latency for 54 MB of
  scattered reads per micro-batch; upstream measured 25 instead of 5.6 min per epoch on a network file system
  (`tft/runner.py`, comment in `make_data_loader`).
* A 1-GPU job (128 GB cgroup) cannot cache the full priors in RAM; it reads from NVMe at ~54 MB per micro-batch,
  which NVMe serves without trouble. Copy time: see section 7.
