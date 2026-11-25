# Slot 62 (fresh explorer): inference fidelity of the shipped transformer

Branch `exp/62-inference-fidelity@097dcd6` (worktree `$HP_WORK/wt/62`, code in `harness/slot62/`). Evidence:
`$HP_WORK/runs/62-fidelity/`. Jobs 18481142 (row map), 18481225 (fixture + engine replay); 18480979 / 18481066 (cancelled
while pending / to resize), 18480982 (OOM at 4 cores), 18481141 (a `time` wrapper bug) were failed set-up runs. About
1.5 CPU core-hours in all, 0 GPU-h.

## Question
Does the transformer the coder actually runs compute the function the network was trained and strictly evaluated as?
A constant gap g between them would be worth about g × 47 MB of S and could be closed without retraining or run
time. Earlier slots had compared only *differences* between containers (slot 03 row screen within −6…+12 % of the GPU
ΔCE; slot 24 region ratio 0.88–0.96), which cannot see an offset common to all containers. Slot 04 had shown that int8
activations are free on the deployed model and that QAT-phase vs fp32 arithmetic is 0.00027 bits/token.

**Not assumed:** that the C++ engine and the GPU strict path agree in absolute terms; that the coder hands the mixer
the same row the trainer scores; that the leader's kernel choices were made for bits rather than speed.

## Method
Slot 07's A19 slice (full package documents 3847–4195, 2,017,613 fed rows, 1,918,387 scored) has GPU strict per-row
log p for the shipped weights (`runs/07-dyneval/p1/A19/frozen.npz`, 1.394890 bits/token). Two comparisons on the same
rows:
1. **Engine vs GPU.** Slot 03's `row_ce` (the entry's engine, int4/int8, true PPMd priors, side channels, inserted rows)
   on a fixture of exactly those documents, now with a per-row bits dump (`ROWBITS`) and a document-range mode. The
   fixture kept the default cap of 8,192 rows per document, so the comparison uses the first 8,192 fed rows of each
   document (1,360,924 scored rows), matched to the GPU rows with the row map below.
2. **Coder vs GPU.** `map_rows.py` gives each scored row's target stream position (`dumpv2.zielspalten`, the trainer's
   own rule) and the inserted-block structure. The target's cost under the transformer channel *inside the coder* comes
   from slot 24's L1 dump of the shipped build (`runs/24-slope/ship/l1_dump.bin`, 0–150 MB, the cost of the coded bits
   under the transformer's own bit probability). Token index → stream position offset 13,023,914, found as the offset
   that makes token → byte a function.

## Numbers
| comparison | rows | GPU strict | other | other − GPU |
|---|---:|---:|---:|---:|
| engine (`row_ce`) vs GPU, first 8,192 rows per doc | 1,360,924 | 1.416222 | 1.416288 | **+0.000066** |
| coder transformer channel vs GPU, all live targets | 1,914,529 | 1.39770 | 1.39752 | **−0.00018** |
| — targets after the last row of an inserted block | 2,856 | 1.4444 | 1.4585 | +0.0141 |
| — targets of rows followed by an inserted block | 348 | 0.0001 | 0.0001 | 0 |

Per-row engine-vs-GPU differences: |d| median 0.006, 99th percentile 0.33, max 2.0 bits (packing/rounding noise,
as slot 07 saw between GPU packings); they cancel in the total. The coder's slightly lower cost is the forced and
known bits the coder does not pay for. Every target is scored exactly once in the slice.

Package-wide (`map_rows.py`): 1,369,215 scored rows end an inserted block. The only coder path where the mixer is
not refreshed after inserted rows is the alias block (`runner.cpp` `AfterStreamByte` → `ObserveTfOnlyByte`, the slot
keeps the row from before the block; neif 1.0 README "transformer output after alias rows", still so in 2.0). On the
slice the block-ending targets cost the coder +0.014 bits more than the GPU path; even if all 1.37 M such targets
behaved that way, the total is ≈ 19 k bits ≈ 2.4 KB. Not worth a change.

## Verdict
Pre-registered kill line: |gap| < 0.002 bits/token. Measured: +0.00007 (engine) and −0.0002 (coder), 10–30 × below
the line; the recoverable value is ≤ 10 KB. **Family dead.** The shipped engine and the coder are faithful to the
trained graph, and the GPU strict evaluation is a correct absolute predictor of the coder's transformer channel
(useful for anyone using strict CE as a proxy).

## The rest of my pre-reading list (all dead before compute, reasons)
| family | why it dies |
|---|---|
| loss allocation / capacity diversion in training | slot 09 part 2: a mixture-aware objective can redirect ≤ 3 % of training effort, ceiling 0.05–0.2 MB |
| comp9-trained, once-paid parameter block | slot 12 measured ≤ 52 % recovery where 89 % is needed; by slot 28's slope a block needs ≥ 58 % of a GPU-trained gain; decoder time ≤ 5 h |
| relative-entropy (channel-simulation) weight coding | a vector/soft code of the weights: slots 23, 35, 48; slot 04 found codebooks no better than uniform steps |
| program-content audit | slot 11 (≤ 16 KB); packed programs are 350 KB of S in all (landscape §2) |
| online-trained second network on freed hours | slots 07, 53; removing the byte LSTM costs only +6.4 KB (landscape §6) |
| bits-back over tokenisation ambiguity | slot 11: mass on non-canonical paths ≈ 3 KB |
| generative warm start of the CPU models | PPMd is already warmed with dictionary codes and word stems (landscape §1.4); ≤ 0.1 MB |
| skeleton-first global coding | slot 14 oracle ≤ 100 KB; layout is slot 59's |

## Next
Nothing in this family. A by-product for the main line: strict GPU CE on a slice equals the coder's transformer
channel within 2e-4 bits/token, so slice-level strict evaluations need no engine re-check.
