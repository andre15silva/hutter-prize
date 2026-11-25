# Slot 49 — GLN halfspace gating of a mixer by the transformer state; CPU timing of sparse-wide int4 MLPs

_2026-11-25. Branch `exp/49-gln-sparse` (worktree `$HP_WORK/wt/49`, from `exp/24-build`), runs
`$HP_RUNS/49-gln-sparse/`. CPU only (berzelius-2026-259). Sources: review ideas 11 and 4
(`docs/notes/41-litreview/nncompress.md` idea 3, `weightcoding.md` idea 3, `arch.md` idea 1). Pre-registration:
`board/log.md` 2026-11-25T08:05Z._

## Answer
TEST1_ANSWER

* **Test 2 (sparse-and-wide MLPs): killed on the CPU, before any GPU time.** On the contest core type (EPYC 9534, one
  pinned core, AVX2 as the release build), d_mlp 2048 at 50 % sparsity costs 1.5–4.6× the time per stored nonzero of
  dense 1024 and **+4.1 h at best** over 487 M tokens (kill lines: 1.5×, 2 h). The down projection is the wall: the
  engine already skips the 87.6 % inactive units, a 2× wider layer doubles the active columns, and with AVX2 a pruned
  column needs as many `vpmaddubsw` as a dense one. No ladder proposal is written.

## Test 1 — GLN-style gating

TEST1_BODY

## Test 2 — sparse-wide int4 MLP kernels

### Method
`harness/sparse49/bench49.cpp` includes the engine's `qmat_dense.cpp` and `qmat_sparse.cpp` and times, per token and
layer (16 layers, one token at a time, sequential), mlp.up (+ relu²/quantise/index epilogue) and mlp.down:

* **Data:** the 16 real mlp.up arenas and the real up inputs (q5) and relu² codes (the down input) of slot 29's
  dump (`runs/29/dump_18423234`, 26 k rows per layer, 4,096 tokens used). The wide up = the real layer plus the
  next layer's rows (2048 × 192); the wide down input = the codes of two real rows of the same layer side by side,
  so the active-unit density stays at today's 12.4 % (≈ 126 of 1024, 253 of 2048). Down weights random int4.
* **Configurations** (equal nonzeros: 196,608 per matrix):

  | | mlp.up | mlp.down |
  |---|---|---|
  | C0 | engine `qgemv_relu2q`, dense 1024 × 192 (G8, int8 in registers) | engine `qsparse4_add`, 1024 int4 columns |
  | C1 | dense 2048 with 50 % zeros (two engine calls) | engine kernel, 2048 columns with zeros |
  | C2 | 4:8 per row: activations re-laid once per token, per row-chunk 2 `vpshufb` + blend gather, 32-B byte ctrl | 4:8 along the column's bytes: 48-B compressed column, `vpshufb` expansion with 96-B per-column ctrl |
  | C2n | as C2, ctrl as nibbles (16 B per row-chunk) | as C2 |
  | C3 | 4:8 pattern shared by the 8 rows of a G8 group: one gather per group-chunk | compressed columns with **one** ctrl per layer (lower bound: not a valid learned mask) |
  | C4 | CSR, unstructured 50 %, scalar | as C1 |

  Every new kernel is checked bit-exact against a scalar reference (up) or the engine kernel (down).
* **Timing:** rdtsc per call; the configurations are interleaved in 8 rounds of 512 tokens on the same tokens (8
  warm-up tokens per block), ratios per round vs C0; random cache pollution of 0 / 0.25 / 1 / 4 MiB per token
  stands in for the rest of the coder. Two jobs (18472656, 18472657, node222).
* **Hours:** extra = 6.9 h·(r_up − 1) + 2.6 h·(r_down − 1), the in-situ split of slot 05 (T_up 6.9 h, T_down 2.6 h of
  49.2 h, ±20 %). C0 without pollution costs 8.6 k / 4.1 k TSC cycles (2.45 GHz) per up / down call, against 7.8 k /
  2.9 k in situ, so the bench is at or slightly above the real cache regime.

### Results (mean of the two jobs; the range is over rounds and jobs)

| config | r_up at 0 / 0.25 / 1 / 4 MiB | r_down | r_total (= per stored nonzero) | extra h |
|---|---|---|---|---|
| C1 | 2.22 / 2.50 / 5.49 / 2.15 | 3.07 / 2.50 / 2.48 / 2.00 | 2.11–4.28 | 10.5–34.9 |
| C2 | 2.22 / 2.93 / 5.39 / 2.08 | 3.89 / 3.50 / 3.49 / 2.80 | 2.24–4.62 | 12.1–36.8 |
| C2n | 2.17 / 2.16 / 2.55 / 1.39 | 3.74 / 3.25 / 3.13 / 2.72 | 1.69–2.78 | 7.2–16.3 |
| **C3** | 1.29 / 1.24 / 1.73 / 1.48 | 2.42 / 1.94 / 1.79 / 1.50 | **1.49–1.75** | **4.1–7.1** |
| C4 | 15.9 / 15.1 / 12.9 / 4.2 | 4.7 / 3.6 / 2.7 / 2.0 | 3.7–12.3 | 25–112 |

Per-round ranges of C3: up 1.00–3.07, down 1.41–3.48. A first, sequential version of the bench (jobs 18472579,
18472625) gave C3 up 1.30–1.35 and down 1.50–2.20 (3.6–5.5 h); its ratios drifted with node load, hence the
interleaved design.

### Why
* **mlp.up**: the dense kernel spends 6 `vpmaddubsw` per row (192 inputs). A per-row 4:8 pattern needs 3 MACs plus 6
  `vpshufb`, 3 blends and 3 ctrl loads, and 1.5–2 B per nonzero instead of 1: ≈ 2× per nonzero. Sharing the pattern by
  the 8 rows of a G8 group amortises the gather (1.24–1.73×) but is a much coarser structure.
* **mlp.down**: the engine's column gather already skips the inactive units. At equal activity a 2048-wide layer has
  2× the active columns; a compressed column must be expanded back to 192 rows before the same 12 `vpmaddubsw` per
  column pair, so the MAC work per active column does not shrink and the expansion is added on top (≥ 1.5× even with
  one shared ctrl, 2.8–3.9× with a real per-column mask).
* **Not on the table:** AVX-512 VBMI/VNNI (`vpermb`, `vpdpbusd`) would make the gathers cheap, but the release is built
  for x86-64-v3 and the prize machine is unknown.

### Mask cost (bits)
12.58 M MLP positions at d_mlp 2048 (up + down, 16 layers); 1 byte of weights = 2 bytes of S.

| mask | b/position | b/nonzero | weights MB | MB of S |
|---|---:|---:|---:|---:|
| learned unstructured 50 % (i.i.d. bound) | 1.000 | 2.00 | 1.57 | 3.1 |
| 4:8 per row, log2(70)/8 | 0.766 | 1.53 | 1.21 | 2.4 |
| 2:4 per row, log2(6)/4 | 0.646 | 1.29 | 1.02 | 2.0 |
| 4:8 shared by 8 rows (C3's up) | 0.096 | 0.19 | 0.15 | 0.30 |
| seeded random support | 0 | 0 | 0 | 0 |

Today's MLP weights cost ≈ 2.5 MB in total, so a learned per-row mask alone is about half of that again; only a
seeded or row-shared mask is cheap, and those are the patterns the literature finds weakest at small size.

### Verdict and next step
**Killed** on both pre-registered lines (prediction: killed, right). What would reopen it: a wide model whose number of
active units stays at today's ≈ 126 per row (then mlp.down is unchanged and C3's up alone costs +1.7–5.0 h, still over
the line at three of four pollution levels), or an AVX-512 target. The GPU ladder (≈ 40 GPU-h) is not proposed.

## Compute
COMPUTE_BODY

## Reproduce
```
source harness/env.sh; cd $HP_WORK/wt/49
# test 1: build (p2l2x20 container), then L1 to 10 % with one GLN49 string per arm (':' separates, not ',')
sbatch -A $HP_ACCOUNT --export=ALL,REV=f33ca03,NAME=49-gln,SRC=$PWD/compressor,CONTAINER=$HP_RUNS/04-qgap/full/arms/p2l2x20/export/container.np2.c5,DEFS="-DL1_HARNESS=1 -DHP49_GLN=1" $HP_WORK/wt/24-build/harness/slurm/ltbuild.sbatch
sbatch -A $HP_ACCOUNT -c 10 -t 10:00:00 --export=ALL,TAG=49-gln-sparse/l1,BUILD=49-gln,ARMFILE=$HP_RUNS/49-gln-sparse/l1/arms.tsv,STOP_PCT=10 harness/gln49/l1run49.sbatch
python3 $HP_REPO/harness/bin/l1_compare.py ctl=$HP_RUNS/49-gln-sparse/l1/ctl F4=... F6=... A4=... A6=...
# test 2: build bench49 in the container (flags in the commit), then
sbatch -A $HP_ACCOUNT --export=ALL,TOKENS=4096 harness/sparse49/bench49.sbatch
```
