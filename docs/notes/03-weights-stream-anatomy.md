# Slot 03 — anatomy of the weight container and of the coder stream

_Design studies of 2026-11-18. Everything in sections 1–4 is a measurement with the command and job
that produced it; section 5 ("What this implies") is judgement and is kept apart._

Scripts: branch `exp/03-anatomy`, worktree `$HP_WORK/wt/03-anatomy`, directory `harness/analysis/`
(small result tables in `harness/analysis/results/`). Run outputs: `$HP_WORK/runs/03-anatomy/`
(`R` below), candidates: `$HP_WORK/runs/03-candidates/`. Upstream code is imported read-only from
`$HP_WORK/upstream/…` with `python -I`; nothing was written into the clones.

| job | what | cores × time |
|---|---|---|
| 18344501 | `np2_ledger.py`: decode, re-encode, byte ledger | 2 × 2.5 min |
| 18344521, 18344537 | `q2_fork31.sbatch`, `q2_tools.sbatch`: build the 3.1 container tool, its `eval_ce`, `stream_ce`; rerun `qat-snap` | 4 × 2 min each |
| 18344541 | `q2_compare.py`: 2.0 weights vs 3.1 weights | 2 × 3 min |
| 18344579 | `q4_bed.sbatch`: coder stream (upstream "bed run") | 4 × 6 min |
| 18344594 (cancelled, my bug), 18344608 | `q3_candidates.py`: curves + 17 candidates | 8 × 5 min |
| 18344603 (OOM, my bug), 18344610 | `q4_stream.py`: units and documents on the stream | 4 × 1 min |
| 18344621 | `q3_cpu_screen.sbatch`: CPU screen of the candidates | 10 × ~15 min |
| 18344596 | `q4_dump.sbatch`: fed rows of the whole stream (upstream "dump run") | 2 × 2 h 27 min |
| 18344763, 18344800 | `q4_rows.py` on the C40 package (second run after a path fix) | 2 × < 1 min |
| 18344657 | `q4_rows.py` on the full dump | 8 × 1 min |
| 18344771 | `q3_row_eval.sbatch`: faithful CPU row screen of the candidates (`row_ce`) | 12 × 22 min |
| 18345885 | `q4_docs.sbatch`: documents, context, word-type overlap (section 4.2) | 8 × 6.5 min |

Total about 15 core-hours, 5 of them the dump run. The GPU screen of section 5 is the lead's job
18345876 (1 A100, not counted here).

---

## 1. Where the container's bytes are (Q1)

`python -I harness/analysis/np2_ledger.py $HP_WORK/upstream/cmix-neif-2.0 <container> R/q1` then
`python -I harness/analysis/q1_report.py R/q1 R/q1`.

**Checks.** The shipped `weights-poc8m_w2048_tf2t3_pruned_v5k_np2.c5` (3,744,629 B, sha256 `729694cb…`)
decodes to 597 tensors (tensor hash `1d9b3176…`, the same hash slot 01 gets). Upstream's NumPy writer
(`np2_container.encode_np`, options `k fw np2`) applied to the *decoded* tensors gives back the shipped
file **byte for byte**; the stored unit order comes out unchanged. So a valid container can be written
from any tensor set without the v5 intermediate, in about 1 minute on one core
(`np2lib.encode_np2`). An instrumented copy of the same writer (also byte-identical) records the coder
position before and after every tensor; the lines below sum to the file size exactly.

### 1.1 Ledger by category

| category | tensors | parameters | coded bytes | share | bits/param | exact zeros |
|---|---:|---:|---:|---:|---:|---:|
| MLP up (16 × 1024×192) | 16 | 3,145,728 | 1,284,410 | 34.30 % | 3.266 | 25.1 % |
| MLP down (16 × 192×1024) | 16 | 3,145,728 | 1,227,987 | 32.79 % | 3.123 | 26.2 % |
| KDA q/k/v/o projections (12 layers) | 48 | 1,769,472 | 689,613 | 18.42 % | 3.118 | 27.5 % |
| KDA gate bottlenecks (forget/output, up+down) | 48 | 589,824 | 229,387 | 6.13 % | 3.111 | 25.2 % |
| attention q/k/v/o projections (4 layers) | 16 | 393,216 | 151,381 | 4.04 % | 3.080 | 29.0 % |
| KDA small f32 tensors (convolutions, dt_bias, beta, decay, norm gate) | 84 | 37,668 | 50,928 | 1.36 % | 10.8 | |
| row scales (bf16, one per int4 row) | 155 | 39,355 | 34,714 | 0.93 % | 7.06 | |
| value embeddings (4 × 208×64) | 4 | 53,248 | 21,708 | 0.58 % | 3.261 | 23.4 % |
| output head (unembedding 208×192) | 1 | 39,936 | 18,890 | 0.50 % | 3.784 | 12.6 % |
| token embedding (216×192) | 1 | 41,472 | 18,166 | 0.49 % | 3.504 | 19.8 % |
| prior embedding (192×208, PPMd distribution in) | 1 | 39,936 | 17,491 | 0.47 % | 3.504 | 17.0 % |
| attention-residual pseudo-queries (`q_mix`, `q_mlp`, `q_final`) | 33 | 6,336 | 8,365 | 0.22 % | 10.6 | |
| preceding-token channel (table + projection) | 2 | 13,088 | 5,801 | 0.15 % | 3.546 | 19.3 % |
| match channel (table + projection) | 2 | 9,744 | 3,775 | 0.10 % | 3.099 | 32.4 % |
| prior-logit mixing head | 1 | 192 | 281 | 0.01 % | 11.7 | |
| activation-quantiser scales | 160 | 168 | 200 | 0.01 % | 9.5 | |
| RoPE `inv_freq` + config (sin/cos tables are recomputed, 0 B) | 5 | 59 | 182 | 0.00 % | | |
| value-embedding coefficients | 4 | 8 | 32 | 0.00 % | | |
| tensor names + metadata (597 heads) | | | 1,638 | 0.04 % | | |
| container header + coder termination (2 streams) | | | 31 | 0.00 % | | |
| bits-back credit: stream-B bytes carried by the order of 92 unit groups | | | −20,349 | −0.54 % | | |
| **total** | 597 | 9,325,178 | **3,744,629** | 100 % | 3.212 | |

* **67.1 % of the container is the 16 MLPs**, 22.5 % the attention/KDA projections, 6.1 % the KDA gates.
  Everything that is not an int4 matrix (f32 side tensors, row scales, names, config) is 96 KB (2.6 %).
* Per layer the cost is flat: 233–247 KB for a KDA block, 194–197 KB for an attention block
  (`results/layers.tsv`); bits/weight vary only between 3.13 and 3.31 across blocks. Per tensor:
  `results/tensors.tsv` (597 rows: shape, parameters, encoding, head/value bytes, bits/param, zero
  fraction, row classes, entropies under each model below).
* The container has no separate normalisation tensors; the "norms" are the per-row scales and
  `output_fused_norm_gate` (64 f32 per KDA layer).

### 1.2 The int4 symbols

9,241,392 weights in 155 tensors, 39,355 rows. Values are stored as integers −7..7 with one bf16 scale
per row.

| value q | 0 | ±1 | ±2 | ±3 | ±4 | ±5 | ±6 | ±7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| share of weights | 25.97 % | 0.24 % | 34.26 % | 6.00 % | 13.27 % | 5.90 % | 4.58 % | 9.71 % |

* **83.2 % of all weights sit on the seven values {0, ±2, ±4, ±7}**; ±1 is practically unused. (The
  QAT ran with a size term that rewards symbol reuse; this is its footprint.)
* Row classes: 101 rows are all-zero, 4 rows have max|q| ≤ 3, no row has max|q| = 1, 39,250 rows use
  the full range. The "0.25 % of rows at 2 bits" of the Fisher allocation are these all-zero rows.

| model of the int4 symbols | bytes | bits/weight | vs shipped |
|---|---:|---:|---:|
| **shipped coder** (24 "width bucket" contexts from row and column magnitude sums, adaptive, shared by all tensors) — measured | 3,668,607 | 3.1758 | |
| same contexts, static entropy per bucket and tensor (no model cost) | 3,657,864 | 3.1665 | −10,743 |
| same contexts, static entropy per bucket, one table for all tensors | 3,671,451 | 3.1783 | +2,843 |
| order-0, one static table for all tensors | 3,695,225 | 3.1988 | +26,618 |
| order-0, static table per tensor (no model cost) | 3,673,329 | 3.1799 | +4,722 |
| order-0, adaptive (KT) per tensor | 3,675,035 | 3.1814 | +6,428 |
| order-0, static table per row (oracle, table cost not counted) | 3,601,817 | 3.1180 | −66,790 |
| order-0, adaptive (KT) per row | 3,782,461 | 3.2744 | +113,854 |
| order-0, static table per column (oracle, table cost not counted) | 3,613,205 | 3.1278 | −55,402 |
| order-0, adaptive (KT) per column | 3,793,097 | 3.2836 | +124,490 |
| fixed 4 bits per weight | 4,620,696 | 4.0000 | +952,089 |

The shipped coder is within 11 KB of the static entropy of its own contexts, and even an oracle that
knew every row's own histogram for free would save only 67 KB (1.8 %). Lossless recoding has no
headroom worth a GPU-hour; this confirms `landscape.md` 7.3 and `community.md` C.4 with numbers for
the 2.0 container.

---

## 2. What the two forks do (Q2)

### 2.1 `OleksandrDreval/cmix-neif-3.1`

Clone: `$HP_WORK/upstream/cmix-neif-3.1`, commit `6ca2864` (14 Nov 2026, 9 commits on top of the 2.0
release commit `35d1957`), GPL-3.0-only. It ships a container of the same file name with
2,535,202 B (sha256 `40428a64…`, same magic `FX2TFWP5`, header K = 20,277, no stored stream-B tail).

**How it gets from 3,744,629 to 2,535,202 B** (from `training/tf/3_train/export/np2/tf1_np_codec.cpp`,
mode `qat-snap`, 1,600 lines; `src/tf1/weights_io_compressed.cpp`; and from decoding its container):

1. `qat-snap` reads a weight set and rewrites it. Inputs are the weights only: no text, no
   activations, no gradients, no training (the README says "zero-retraining"). For each matrix it
   builds weight-derived Gram matrices and runs a greedy coordinate descent that moves every weight
   to one of {0, ±2, ±4, ±7} under a "rate" penalty (0 / 2.1 / 3.4 / 4.0 bits) with hand-set
   multipliers per tensor family, then rescales the row scales by fixed factors α (1.58 for MLP up,
   1.19 for MLP down and gates, …) to compensate for the shrinkage.
2. All row scales and bf16-valued f32 tensors of stream A are rounded from 7 to 4 mantissa bits.
3. A new entropy coder for stream A (sign-magnitude, mixed 2-d/3-d neighbour contexts) that has no
   way to store a value off the 4-magnitude grid in stream A.

**Measured effect on the weights** (job 18344541: `tf1_np_codec dump` of the shipped 3.1 container →
`R/q2/c31_shipped.raw`; `q2_compare.py` matches the freely ordered units of the two sets by row
similarity — all 92 groups are ordered differently — and finds no sign flip among 9.24 M weights):

* **47.5 % of the int4 weights differ from 2.0.** Exact zeros 25.97 % → 45.94 %. Off-grid values
  16.8 % → 0.16 % (the remainder is the untouched output head).
* Transitions, per cent of all weights (rows: |q| in 2.0, columns: |q| in 3.1):

  | 2.0 \ 3.1 | 0 | 2 | 4 | 7 | other |
  |---|---:|---:|---:|---:|---:|
  | 0 | 25.95 | 0.01 | 0.01 | | |
  | 1 | 0.18 | 0.02 | | | 0.04 |
  | 2 | **18.03** | 16.23 | | | |
  | 3 | 0.77 | 4.96 | 0.42 | | 0.05 |
  | 4 | 0.77 | **7.32** | 5.18 | | |
  | 5 | 0.15 | 0.87 | 4.55 | 0.14 | 0.04 |
  | 6 | 0.05 | 0.24 | 3.55 | 0.72 | 0.03 |
  | 7 | 0.05 | 0.14 | **4.53** | 4.99 | |

  More than half of the ±2 weights are zeroed, more than half of the ±4 become ±2, half of the ±7
  become ±4. |Δq| is 1 step for 10.9 % of weights, 2 steps for 29.1 %, ≥ 3 steps for 7.6 %.
* Relative Frobenius error of the effective weights (q × row scale, i.e. after the α rescaling):

  | tensor family | weights changed | zeros 2.0 → 3.1 | relative error | cosine |
  |---|---:|---:|---:|---:|
  | MLP up | 69.0 % | 25.1 → 52.5 % | 0.356 | 0.936 |
  | MLP down | 50.0 % | 26.2 → 54.2 % | 0.476 | 0.878 |
  | KDA gate bottlenecks | 35.4 % | 25.2 → 38.4 % | 0.334 | 0.943 |
  | KDA q/k/v/o projections | 18.2 % | 27.5 → 28.6 % | 0.188 | 0.982 |
  | attention q/k/v/o projections | 17.2 % | 29.0 → 29.9 % | 0.152 | 0.988 |
  | embeddings, prior embedding, side channels | 24–35 % | +1–4 points | 0.23–0.27 | 0.965–0.974 |
  | output head | 0 % | unchanged | 0 | 1 |

  Per tensor: median 0.30, maximum 0.55 (`results/q2_fork31_diff.tsv`). Row scales: 98.3 % changed,
  mean change 33 %; f32 tensors: 91 % changed, mean 2.4 % (the mantissa rounding).
* **Decoding is exact with respect to its own (changed) weights**: two builds of its reader give the
  same tensor dump (sha256 `50ceb818…`), and its writer checks a read-back. It is not a recoding of
  the 2.0 weights.
* **Split of the saving.** The 3.1 weights written with the *unchanged 2.0 writer* take
  **2,575,055 B** (`R/q2/c31_shipped.np2.c5`). So of the 1,209,427 B per copy, 1,169,574 B (96.7 %)
  come from changing the weights and 39,853 B (3.3 %) from the new coder.
* **Reproduction with its tool.** `tf1_np_codec qat-snap` (defaults) on the decoded 2.0 tensors
  writes 2,535,361 B; stream A is within 159 B of the shipped one (jobs 18344521/18344537). The
  written file is not readable: the tool hard-codes K = 20,277 and writes no stream B, while the
  unit order of the input still spells the 2.0 stream B (20,349 B carried + 336 B stored); its own
  read-back aborts ("buffer overflow detected"). The shipped file therefore came from an
  intermediate that is not in the repository. Running `qat-snap` again on the 3.1 weights gives
  2,012,420 B: the procedure keeps removing weights each time it is applied.
* **What accuracy evidence the fork has.** Only `tools_src/eval_ce.cpp`: 73 K bytes of raw XML
  (`prof_input/`, the PGO inputs — not the coder stream), fixed order-0 prior, no side channels; the
  check passes if the *online fast-weight head* stays below 5.0 bits/byte. Run here with both
  engines (job 18344521):

  | weights | base head, bits/byte | fast-weight head, bits/byte |
  |---|---:|---:|
  | 2.0 | 5.868 | 2.713 |
  | 3.1 | 6.946 | 2.673 |

  The input is far from what the model was trained on (5.9 bits/byte with the original weights), so
  this says little either way, but the number the fork watches is the head that relearns online, and
  the frozen model is 1.08 bits/byte worse on its own benchmark. The "projected S = 90,969,263" is
  the 2.0 payload plus the smaller files (`CHANGES.md`); no payload was measured with the new weights.
* **What the 3.1 weights cost in accuracy, measured here.** On the faithful CPU row screen (section 3.1:
  300 documents of the C40 package, the entry's own engine, true PPMd priors and side channels, job
  18344771) the primary head goes from **1.3860 bits/token (2.0 weights) to 2.4892 (3.1 weights in the
  3.1 engine)**, +1.10 bits/token. The same weights converted to the 2.0 format and run in the 2.0
  engine give 2.4894, so the conversion (`c16-fork31`) is faithful. Break-even for its −1.17 MB per copy
  is 0.041 bits/token: the measured loss is about 27 times that. On the GPU over the whole C40
  package (section 5.1): 1.27996 → 2.29290 bits/token, **+1.013**, 25 × the break-even.

For the evaluator: `c16-fork31` in the candidate manifest is this weight set as a valid 2.0-format
container plus decoded tensors.

### 2.2 `thomas-lanning/cmix-neif-2.0`

Clone: `$HP_WORK/upstream/lanning-cmix-neif-2.0`, commit `8bcddd4` (18 Nov 2026, 93 commits),
GPL-3.0. The compressor source differs from 2.0 by one guarded fingerprint line; the work is under
`research/`. It still ships the unchanged 2.0 container.

* **Lossless recoding** (`research/ans/`): sign-flipped but equivalent rows (−346 B), then rANS with
  row/column-adaptive and "earlier row as predictor" models for 73 matrices inside the NP2 stream,
  keeping the 20,349 carried bytes. Weights 3,744,629 → 3,729,984 B (**−14,645 B per copy**), packed
  decoder +2,077 B, S = 93,363,825 "if the payload is identical" (−25,131 B;
  `research/ans/wide-row-result.json`). Verified by its author on a 200 KB / 20 MB prefix, no full
  run. **Not rebuilt here** (the containers are not in the repository, only hashes); the size is
  consistent with section 1.2, where 11–67 KB per copy is all an ideal recoding could gain.
* **Lossy trials** (`research/quant/hosted-results.json`): all touch ≤ 20 KB of weights; proxies on
  12–48 articles disagree in sign between "discovery" and "confirmation" sets; one frozen lossy
  model was run through the real coder on 4.7 M positions: +86 B measured where the head estimate
  predicted −76 B. Its measured ratio of real mixed-coder bytes to primary-head estimate on 24
  articles is 0.748 (beehive's proxy uses 0.93).
* Of interest as tooling: `research/quant/replay.cpp` replays the primary head on fixture windows
  with true PPMd priors and prompt rows on CPU (18 s per candidate for 34.7 K positions). We did not
  build it.

---

## 3. Container size versus distortion without retraining (Q3)

`python -I harness/analysis/q3_candidates.py $HP_WORK/upstream/cmix-neif-2.0 R/q1/decoded.npz
$HP_WORK/runs/03-candidates --procs 8 --extra fork31=R/q2/c31_shipped.raw` (job 18344608).

Families (definitions in the script header). All leave stream B (output head, `q_final`, RoPE, config)
untouched: stream B is 20,685 B of which 20,349 are already carried by the unit orders, so shrinking it
saves nothing and breaks the writer.

* **zero** — set to zero the weights with the smallest |q|·row scale / RMS(tensor), globally.
* **snap7** — project rows onto {0, ±2, ±4, ±7} (nearest value; the ties 1 → 0|2 and 3 → 2|4 alternate
  along the row so that its sum of squares is kept); rows with the smallest relative change first.
* **snap5** — the same onto the best five values, {0, ±2, ±5} (least squared change).
* **rows** — remove the MLP units with the smallest ‖up row‖·‖down column‖ in every block (down
  column zeroed, up row replaced by a one-entry marker so that the unit order stays decodable).
* **bf16** — round all row scales and bf16-valued f32 tensors from 7 to m mantissa bits.

Distortion "rel. error" = RMS over the int4 weights of the per-tensor relative Frobenius error of
q × row scale. Curve points are estimated sizes (static entropy under the shipped coder's contexts;
against the real writer the estimate was off by −2 % to +11 % of the saving on the 16 candidates);
`results/curves.tsv` has all 42 points.

| family | parameter → Δ container (estimate), rel. error |
|---|---|
| zero (fraction zeroed) | 1 %: −34 K, 0.03 · 4 %: −80 K, 0.08 · 10 %: −177 K, 0.15 · 20 %: −435 K, 0.24 · 30 %: −804 K, 0.31 · 40 %: −1.39 M, 0.39 · 50 %: −1.95 M, 0.52 |
| snap7 (fraction of rows) | 20 %: −32 K, 0.04 · 50 %: −170 K, 0.08 · 80 %: −382 K, 0.10 · 100 %: −625 K, 0.12 |
| snap5 (fraction of rows) | 30 %: −71 K, 0.11 · 50 %: −266 K, 0.16 · 80 %: −724 K, 0.21 · 100 %: −1.03 M, 0.23 |
| rows (fraction of units) | 1 %: −20 K, 0.07 · 4 %: −86 K, 0.14 · 10 %: −222 K, 0.23 · 20 %: −462 K, 0.34 · 30 %: −705 K, 0.42 · 50 %: −1.20 M, 0.55 |

Per byte saved, the grid projections distort the weights least (snap7: −617 K at 0.12; snap5: −1.02 M at
0.23), magnitude zeroing is in the middle (−633 K at 0.27), removing units is worst (−608 K at 0.39).
Weight-space error is not loss; that is what the candidates are for.

### 3.1 Candidate manifest

`$HP_WORK/runs/03-candidates/MANIFEST.tsv` (copy in `results/`). Every `<id>/<id>.np2.c5` was written
by upstream's writer and read back identical; `<id>/<id>.raw` is the FX2TFW01 dump of the same tensors
(the two inputs of `harness/gpu/convert_weights.sh`). All 92 unit groups and K = 20,349 B are kept in
every candidate. `ROWSTATS.tsv` lists the row classes (the `zero-*` sets have 146–427 all-zero rows with
a non-zero scale; the `rows-*` sets have marker rows with max|q| ≤ 4).

Two CPU screens were run on every candidate (`results/cpu_screen.tsv`, `results/row_eval_c40.tsv`):

* **row screen** (`row_ce.cpp` + `row_fixture.py`, `q3_row_eval.sbatch`, job 18344771) — the faithful
  one. The entry's inference engine with deployed numerics (int4 weights, int8 activations and KV)
  replays fed rows of the C40 training package: true (trimmed) PPMd priors, match and preceding-token
  channels, inserted prompt rows, upstream's target/score rules (`dumpv2.zielspalten`, imported).
  Sample: 300 whole documents behind the redirect run, drawn with probability ∝ min(rows, 8,192),
  first 8,192 fed rows each; 1,510,314 fed rows, 1,423,022 scored. The shipped weights score
  1.3860 bits/token here (GPU strict evaluation of the whole C40 package: 1.27996; the sample has no
  redirect run and caps long documents, so the absolute values differ). Primary head only, no
  fast-weight head, no mixing.
* **stream screen** (`stream_ce.cpp`, `q3_cpu_screen.sbatch`, job 18344621): 300 pages sampled by
  length, first 4,096 stream bytes each, 1,065,911 scored bytes, a fixed order-0 prior in place of
  the PPMd distribution, no match channel, no inserted rows. The model is far off its training
  distribution here (2.71 bits/byte for the shipped weights) and the screen is not monotone for small
  changes (c15 "improves" by 0.18 bits/byte); kept only as a record, do not use it.

| id | family | parameter | container bytes | Δ bytes | rel. error | weights changed | stream screen Δ bits/byte | **row screen Δ bits/token** | break-even Δ bits/token |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| c00-identity | identity | 0 | 3,744,629 | 0 | 0.000 | 0.0 % | +0.0000 | **+0.0000** | |
| c01-zero-m0100k | zero | 0.05566 | 3,636,590 | −108,039 | 0.102 | 5.6 % | +1.0650 | **+0.2425** | 0.0038 |
| c02-zero-m0300k | zero | 0.15405 | 3,411,180 | −333,449 | 0.200 | 15.4 % | +2.7046 | **+0.8535** | 0.0118 |
| c03-zero-m0600k | zero | 0.25098 | 3,112,106 | −632,523 | 0.272 | 25.1 % | +5.2060 | **+2.2690** | 0.0224 |
| c04-zero-m1200k | zero | 0.37134 | 2,541,524 | −1,203,105 | 0.362 | 37.1 % | +6.5026 | **+4.7977** | 0.0425 |
| c05-snap7-m0100k | snap7 | 0.37158 | 3,641,912 | −102,717 | 0.063 | 4.6 % | +0.0535 | **+0.0230** | 0.0036 |
| c06-snap7-m0300k | snap7 | 0.70068 | 3,439,705 | −304,924 | 0.097 | 11.1 % | +0.4258 | **+0.0654** | 0.0108 |
| c07-snap7-full | snap7 | 1 | 3,127,593 | −617,036 | 0.119 | 16.7 % | +0.7942 | **+0.1066** | 0.0218 |
| c08-snap5-full | snap5 | 1 | 2,728,639 | −1,015,990 | 0.230 | 33.9 % | +1.0318 | **+0.5437** | 0.0359 |
| c09-rows-m0100k | rows | 0.04658 | 3,642,418 | −102,211 | 0.155 | 2.3 % | +0.7622 | **+0.1931** | 0.0036 |
| c10-rows-m0300k | rows | 0.13359 | 3,439,318 | −305,311 | 0.271 | 6.7 % | +1.7755 | **+0.6470** | 0.0108 |
| c11-rows-m0600k | rows | 0.25752 | 3,136,260 | −608,369 | 0.386 | 12.9 % | +3.0012 | **+1.3112** | 0.0215 |
| c12-rows-m1200k | rows | 0.4998 | 2,534,523 | −1,210,106 | 0.553 | 25.2 % | +5.1302 | **+2.1764** | 0.0428 |
| c13-bf16-m5 | bf16 | 5 | 3,733,252 | −11,377 | 0.007 | 0.0 % | −0.0067 | **+0.0005** | 0.0004 |
| c14-bf16-m4 | bf16 | 4 | 3,724,887 | −19,742 | 0.014 | 0.0 % | +0.0427 | **+0.0024** | 0.0007 |
| c15-bf16-m3 | bf16 | 3 | 3,715,711 | −28,918 | 0.028 | 0.0 % | −0.1820 | **+0.0101** | 0.0010 |
| c16-fork31 | external | 0 | 2,575,055 | −1,169,574 | 0.372 | 47.7 % | +1.4529 | **+1.1034** | 0.0413 |

Break-even from the proxy ΔS ≈ 0.93·ΔCE·N/8 + 2·ΔC (N = 487,298,491 scored positions):
ΔCE < |ΔC| / 28.3 MB per bit/token.

**On the row screen no candidate reaches its break-even.** The nearest are c13 (bf16 scales with 5
mantissa bits: +0.0005 against 0.0004, i.e. at break-even within the noise of the proxy, worth at most
a few KB either way), c05 (snap7 on 37 % of rows: 6 × over) and c07 (all rows on {0, ±2, ±4, ±7}: 5 ×
over). Magnitude zeroing and removing MLP units are 50–100 × over. Per byte saved the ranking is
snap7 < bf16 < snap5 < rows ≈ zero — the order of weight-space error per byte from section 3, but the
loss grows much faster than the error. Section 5.1 has the GPU numbers on the whole C40 package (same
verdict and ranking; the row screen is within −6 % … +12 % of every GPU ΔCE).

**Why zeroing "the smallest 5.6 %" (c01) costs +18 %** (`q3_why_zero.py`, job 18346004; candidate units
matched back to the shipped order with `align_units`; `results/q3_why_zero_report.txt`,
`results/q3_why_c01-zero-m0100k.tsv`). Because almost every weight sits on the same few levels, the
global threshold on |q|·scale/RMS(tensor) is in effect a threshold on *row scale relative to the
tensor's RMS*: 92.5 % of the zeroed weights were ±2, and the cut lands wherever row scales vary most,
not where weights matter least. MLPs, two thirds of the container, are almost untouched (MLP down
0.2 % zeroed, MLP up 5.1 %); the hits go to the tensors with the widest spread of row scales (row-scale
CV 0.4–0.67): the **query/key projections of the four softmax-attention layers** (16.1 % of their weights
zeroed, key projections up to 31 %, 70 of their 2,048 rows wiped out completely, i.e. whole query/key
dimensions removed), the **KDA q/k/v/o projections** (11.9 %, 41 % of everything zeroed), and **every
input table** — token embedding 19.8 %, PPMd prior embedding 25.2 %, value embeddings 22.4 %, the
preceding-token table 27.6 % with 58 of its 434 rows wiped. These sit on the path of every row (inputs)
or set the attention pattern (q·k), and the per-tensor relative errors there are 0.15–0.19, against
0.10 for MLP up. Removing the same number of bytes inside the MLPs only (c09, whole units) costs
+0.19 on the row screen instead of +0.24, and the grid projection c05 (no row loses its largest weights;
0.04 % of weights zeroed) +0.023. Rows newly all-zero with their scale kept: 146 in c01 (ROWSTATS,
exact); the script counts 164, and also 18 in c05/c09, which is a matching artefact — the 101 rows that
were already all-zero cannot be matched by similarity — so the per-category row counts above may be
off by up to 18. So c01 is not evidence that the network has no
small weights to spare; it is evidence that a magnitude criterion normalised per tensor is the wrong
criterion. A per-row (or loss-aware) criterion restricted to the MLPs would be the fair version; it
was not built.

---

## 4. Coder-stream statistics (Q4)

Stream: `R/bed/censpruef_strom.bin`, 501,062,281 B, sha256 `c35d3073…` (job 18344579, upstream's bed
run; identical to the published hash and to the lead's package job). 208 distinct byte values,
243,425 page anchors.

### 4.1 Row reduction from word-level units

`python -I harness/analysis/q4_stream.py R/bed/censpruef_strom.bin R/q4` (job 18344610).
The dictionary transform (`src/preprocess/dictionary.cpp`) writes a known word as a code of 1–3
bytes ≥ 0x80 (`[80-CF]`, `[D0-FF][80-CF]`, `[F0-FF][D0-FF][80-CF]`); 0x0C escapes one literal byte
(each UTF-8 byte of non-ASCII text costs two stream bytes); 0x40 / 0x07 mark a capitalised / upper-case
word. **Spaces and punctuation stay single bytes**, also between two dictionary words.

Unit definitions: **U1** dictionary code = 1 unit, every other byte 1 unit (the bound asked for);
**U2** + escape pair = 1 unit; **U3** + a case mark joins the following unit; **U4** + one space in
front of a dictionary word joins that word.

| zone | stream bytes | U1 units | rows saved U1 | U2 | U3 | U4 | bytes in codes |
|---|---:|---:|---:|---:|---:|---:|---:|
| metadata blocks (transformer off) | 13,023,914 | 12,869,026 | 1.2 % | 1.2 % | 1.2 % | 1.2 % | (not text) |
| text start (3 pseudo-articles) | 2,258,181 | 1,974,367 | 12.6 % | 12.7 % | 25.0 % | 26.8 % | 20.6 % |
| redirect block | 3,650,712 | 2,980,991 | 18.3 % | 18.7 % | 28.4 % | 35.6 % | 35.4 % |
| articles before the calendar block | 275,301,043 | 227,530,231 | 17.4 % | 18.3 % | 24.2 % | 42.3 % | 39.4 % |
| calendar block | 10,089,915 | 8,827,907 | 12.5 % | 14.1 % | 21.4 % | 30.5 % | 26.1 % |
| articles after the calendar block | 158,861,374 | 132,343,871 | 16.7 % | 17.9 % | 25.1 % | 42.3 % | 37.9 % |
| census pages | 21,739,412 | 18,165,666 | 16.4 % | 16.8 % | 24.7 % | 40.9 % | 36.9 % |
| image pages | 2,687,277 | 2,209,924 | 17.8 % | 17.9 % | 27.1 % | 39.8 % | 38.7 % |
| `Wikipedia:` pages | 9,148,404 | 7,779,873 | 15.0 % | 15.4 % | 22.5 % | 33.7 % | 31.9 % |
| disambiguation pages | 4,295,807 | 3,569,640 | 16.9 % | 18.1 % | 26.2 % | 40.4 % | 36.4 % |
| **all text zones (transformer on)** | **488,038,367** | **405,387,501** | **16.9 %** | 17.9 % | 24.5 % | **41.7 %** | 38.2 % |

In the text zones: 103,800,063 dictionary codes (38.5 % of them 1 byte, 43.5 % 2 bytes, 18.1 % 3 bytes;
mean 1.80 B) hold 38.2 % of the bytes. Distribution of bytes per U1 unit: 84.2 % of units are 1 byte,
11.1 % 2 bytes, 4.6 % 3 bytes; mean 1.204 bytes per unit. The other bytes: 17.2 % of the stream are single
spaces directly in front of a dictionary word, 6.6 % case marks, 1.9 % escape pairs, 36.1 % other single
bytes (punctuation, markup, digits, letters of words not in the dictionary, newlines).

**Over the rows the transformer is actually fed** (`python -I harness/analysis/q4_rows.py
R/dump/paket-zeilen.bin R/bed/censpruef_strom.bin R/q4`, job 18344657 on the dump run 18344596;
`results/q4_rows_full_report.md`). The dump holds 543,832,785 fed rows (incl. one pre-gate row the
package skips): 487,865,904 stream rows and 55,966,881 inserted prompt rows (10.3 %; titles, link
context, metadata prompts, redirect prompts). Inserted rows are already shorter units (prompts carry
whole titles and names in fewer dictionary codes), so they shrink less:

| fed rows | count | U1 | U2 | U3 | U4 |
|---|---:|---:|---:|---:|---:|
| all | 543,832,785 | 453,783,226 (−16.6 %) | 448,828,667 (−17.5 %) | 412,552,399 (−24.1 %) | 322,532,091 (−40.7 %) |
| stream rows | 487,865,904 | 405,215,049 (−16.9 %) | 400,481,089 (−17.9 %) | 368,235,843 (−24.5 %) | 284,322,319 (−41.7 %) |
| inserted rows | 55,966,881 | 48,568,177 (−13.2 %) | 48,347,578 (−13.6 %) | 44,316,556 (−20.8 %) | 38,209,772 (−31.7 %) |

So the bound asked for (one row per dictionary code, U1) is **−16.6 % of the transformer's rows**;
folding case marks and the space in front of a word into the word (U3/U4) gives −24 % / −41 %. The
rows saved are those inside multi-byte codes and the space/case bytes; how many bits those rows
cost today was not measured (the expectation is: few, since a code's continuation byte is largely
determined by its prefix), so rows saved is a time bound, not a bits bound. The C40 package gives −14.8 / −15.1 / −23.1 / −33.9 % (`results/q4_rows_c40_report.md`).

### 4.2 Documents and context

`python -I harness/analysis/q4_docs.py <baseline>/compressor/training/tf/2_package R/dump/paket-zeilen.bin
R/dump/zonenmaske.u8 R/bed/censpruef_strom.bin R/q4_docs --c40 $HP_WORK/pkg/neif2-c40` (job 18345885,
8 cores, 6.5 min, 40 GB; `results/q4_docs_report.md`, `doc_lengths.tsv`, `context_shares.tsv`,
`type_overlap.tsv`).

**Definition used = the trainer's.** Documents are built with upstream's own package code
(`2_package/dumpv2.py`, imported read-only, as `mk_pkgdump.py` calls it): starts from flag bit2 of the
dump, header and pre-gate row skipped (skip 1, shift 13,023,920), pieces cut at 2^17 fed rows,
closing tokens from the zone mask, scored rows = `zielspalten(...).bewerte`. Checks: on C40 this
construction gives exactly the package's `doc-rows.int64` (4,844 documents); on the full dump it gives
**487,298,491 scored rows, the published number**, 172,458 documents, 18 without closing token, no
extra cuts (the coder already cuts at 2^17 coded tokens: the 3 text-start pseudo-articles are 25
documents of ~131 K rows, the merged redirect run 134). "Rows" below are **fed rows** (stream rows
plus inserted prompt rows; a document has 325 inserted rows on average, median 320, of which only ~40
come before its first stream row — the rest are interleaved with the text) and "context" is the number of fed rows of the same document in front of a scored row.

**Document lengths** (fed rows): mean 3,153, p10 381, p25 580, **median 1,411**, p75 3,480, p90 7,601,
p99 24,047, max 131,038.

| document length (fed rows) | documents | share of documents | share of fed rows | share of scored rows |
|---|---:|---:|---:|---:|
| 1 – 256 | 11,649 | 6.8 % | 0.4 % | 0.3 % |
| 257 – 512 | 24,146 | 14.0 % | 1.9 % | 0.7 % |
| 513 – 1,024 | 34,618 | 20.1 % | 4.6 % | 3.1 % |
| 1,025 – 2,048 | 34,593 | 20.1 % | 9.4 % | 8.5 % |
| 2,049 – 4,096 | 30,879 | 17.9 % | 16.5 % | 16.5 % |
| 4,097 – 8,192 | 21,003 | 12.2 % | 22.1 % | 23.0 % |
| 8,193 – 32,768 | 14,920 | 8.7 % | 38.5 % | 41.4 % |
| > 32,768 | 650 | 0.4 % | 6.6 % | 6.4 % |

61 % of documents fit inside one 2,048-row window, but they hold only 12.6 % of the scored rows.

**Scored positions by context in front of them**, as trained (P = 0) and if each document were
preceded by the last P fed rows of the previous document in stream order:

| context in front | < 256 | < 512 | < 1,024 | < 2,048 (window not full) | mean window fill |
|---|---:|---:|---:|---:|---:|
| own document only (as trained) | 2.27 % | 8.09 % | 19.87 % | **36.90 %** | 81.2 % |
| + last 512 rows of the previous document | 0.09 % | 0.40 % | 8.30 % | 29.34 % | 89.4 % |
| + last 1,024 rows | 0.09 % | 0.40 % | 1.95 % | 20.97 % | 94.5 % |
| + last 2,048 rows | 0.09 % | 0.40 % | 1.95 % | 8.47 % | 97.2 % |

By zone (share of the zone's own scored rows; P = 0 unless stated):

| zone | scored rows | share of all | docs ≤ 2,048 rows | < 256 | < 512 | < 1,024 | < 2,048 | fill | < 2,048, P = 512 | < 2,048, P = 1,024 | fill, P = 1,024 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| text start | 1,563,724 | 0.3 % | 0 % | 0.2 % | 0.4 % | 0.8 % | 1.7 % | 99.2 % | 1.3 % | 0.9 % | 99.7 % |
| redirect block | 3,650,916 | 0.7 % | 29 % | 0.4 % | 0.8 % | 1.6 % | 3.1 % | 98.4 % | 2.4 % | 1.7 % | 99.5 % |
| articles before the calendar block | 275,300,794 | 56.5 % | 44 % | 2.1 % | 7.8 % | 19.1 % | 36.6 % | 81.7 % | 28.7 % | 20.1 % | 95.1 % |
| calendar block | 10,089,915 | 2.1 % | 68 % | 0.5 % | 8.1 % | 24.5 % | 41.3 % | 78.2 % | 35.0 % | 24.6 % | 95.2 % |
| articles after the calendar block | 158,861,373 | 32.6 % | 41 % | 1.6 % | 6.5 % | 16.9 % | 33.4 % | 83.7 % | 25.9 % | 17.6 % | 95.9 % |
| census pages | 21,739,412 | 4.5 % | 91 % | 1.7 % | 11.0 % | 37.9 % | 63.2 % | 66.7 % | 53.8 % | 43.5 % | 87.4 % |
| image pages | 2,645,553 | 0.5 % | 100 % | 65.2 % | 91.8 % | 99.4 % | 99.9 % | 11.4 % | 99.9 % | 99.9 % | 27.8 % |
| `Wikipedia:` pages | 9,144,755 | 1.9 % | 41 % | 1.4 % | 3.3 % | 7.1 % | 13.7 % | 93.1 % | 10.6 % | 7.5 % | 97.9 % |
| disambiguation pages | 4,295,807 | 0.9 % | 96 % | 8.3 % | 37.9 % | 75.2 % | 93.7 % | 38.4 % | 88.7 % | 82.8 % | 69.0 % |

(A document's zone is the zone of its first stream row. Image and disambiguation pages are runs of
short pages, so a 512/1,024-row prefix of the previous one is itself short.) The almost-empty window
is rare: only 2.3 % of scored rows have fewer than 256 rows in front (every document contributes at
most 256 such rows, and the scored rows sit mostly in documents of several thousand rows). The
partly-filled window is common: 36.9 % of scored rows
see fewer than 2,048 rows; a 1,024-row carry-over would fill it for 15.9 points of them, a 2,048-row
one for 28.4 points.

**What is in the previous document — word types** (stream only, pages behind the redirect block;
a "type" is a dictionary code, case folded because case marks are separate bytes). 172,277 pages,
102,995,447 dictionary-word tokens, of which 38,302,138 (37.2 %) are the first occurrence of their
type in their page — the only word tokens whose type a cross-document prefix can newly show. For
those, the share whose type occurs in:

| other context | pooled over pages | mean over pages | rare types only (document frequency < 1 % of pages; 27.3 % of first occurrences) |
|---|---:|---:|---:|
| previous page (whole) | 24.9 % | 36.5 % | 7.8 % |
| last 1,024 B of the previous page | 11.9 % | 27.8 % | 3.0 % |
| last 512 B of the previous page | 8.0 % | 23.3 % | 1.9 % |
| page 2 before | 23.9 % | 35.2 % | 6.9 % |
| page 10 before | 22.2 % | 33.0 % | 5.6 % |
| page 100 before | 19.3 % | 29.4 % | 3.3 % |
| random earlier page | 14.5 % | 24.5 % | 0.6 % |
| last 1,024 B of a random earlier page | 7.7 % | 17.2 % | 0.2 % |

The embedding order does put related pages next to each other: for rare types the previous page is
13 × richer than a random one, and the effect decays slowly (page 100 before is still 5 × random).
But what a window-sized carry-over would actually show is small: the last 1,024 bytes of the previous
page contain 11.9 % of a page's new types against 7.7 % for any page, an excess of 4.2 points of the
first occurrences, or 2.8 points (≈ 0.29 M tokens over the whole stream) for the rare ones. Most of
the shared vocabulary of a related page is in its body, not in its tail.

**Direct measurement without retraining** (row screen of section 3.1, job 18344771, same 300 C40
documents, shipped weights): feeding the last 256 / 2,048 fed rows of the previous document in front
of each document, with no reset between them, makes the primary head **worse**: 1.3860 →
1.3910 / 1.3935 bits/token (+0.005 / +0.007); the first 256 rows of each document lose most
(0.948 → 0.995 / 1.002), rows beyond 2,048 lose 0.003. The model was trained with a reset at every
document and uses that. The same screen does not show the empty window as expensive either: by
position in the document the rows cost 0.948 (rows 0–255), 1.207 (256–1,023), 1.544 (1,024–2,047)
and 1.392 bits/token (≥ 2,048) — position is confounded with content (prompt rows and titles come
first), so this is no estimate of what a filled window would give.

---

## 5. What this implies (judgement, not measurement)

_Everything in this section is the author's reading of sections 1–4 and of the GPU screen below; the
numbers it quotes are measured, the conclusions are not._

### 5.1 Post-hoc weight changes (lever C)

**GPU screen, measured** (lead's job 18345876, 1 A100, 66 min; slot 01's `eval_container.sh`, strict
deployed numerics; `$HP_WORK/runs/l0-screen03/18345876/results.tsv`). Bits/token over the 23,847,433
scored positions of the C40 package; control c00 = **1.279962** (identical to the bring-up). ΔS is the
proxy 0.93·ΔCE·N/8 + 2·ΔC with the full-stream N, i.e. it applies the C40 ΔCE to the whole stream. **C40
is the first 40 MB of the stream only** (text start, redirect block, ~20 MB of articles): these numbers
rank the candidates, they are not full-stream values.

| id | Δ container per copy | bits/token | **ΔCE** | break-even ΔCE (\|ΔC\|/28.3 MB) | ΔCE / break-even | proxy ΔS | row screen ΔCE (CPU, 300 docs) |
|---|---:|---:|---:|---:|---:|---:|---:|
| c01-zero-m0100k | −108,039 | 1.5124 | +0.2325 | 0.0038 | 61 × | +12.95 MB | +0.2425 |
| c02-zero-m0300k | −333,449 | 2.0817 | +0.8018 | 0.0118 | 68 × | +44.75 MB | +0.8535 |
| c03-zero-m0600k | −632,523 | 3.4906 | +2.2107 | 0.0224 | 99 × | +123.97 MB | +2.2690 |
| c04-zero-m1200k | −1,203,105 | 6.1571 | +4.8772 | 0.0425 | 115 × | +273.88 MB | +4.7977 |
| c05-snap7-m0100k | −102,717 | 1.3004 | +0.0205 | 0.0036 | 6 × | +0.96 MB | +0.0230 |
| c06-snap7-m0300k | −304,924 | 1.3382 | +0.0583 | 0.0108 | 5 × | +2.69 MB | +0.0654 |
| c07-snap7-full | −617,036 | 1.3756 | +0.0957 | 0.0218 | 4.4 × | +4.18 MB | +0.1066 |
| c08-snap5-full | −1,015,990 | 1.8122 | +0.5322 | 0.0359 | 15 × | +28.12 MB | +0.5437 |
| c09-rows-m0100k | −102,211 | 1.4591 | +0.1792 | 0.0036 | 50 × | +9.95 MB | +0.1931 |
| c10-rows-m0300k | −305,311 | 1.8752 | +0.5952 | 0.0108 | 55 × | +33.11 MB | +0.6470 |
| c11-rows-m0600k | −608,369 | 2.4982 | +1.2182 | 0.0215 | 57 × | +67.79 MB | +1.3112 |
| c12-rows-m1200k | −1,210,106 | 3.3296 | +2.0496 | 0.0428 | 48 × | +113.69 MB | +2.1764 |
| c13-bf16-m5 | −11,377 | 1.2805 | +0.0006 | 0.0004 | 1.4 × | +0.009 MB | +0.0005 |
| c14-bf16-m4 | −19,742 | 1.2822 | +0.0022 | 0.0007 | 3 × | +0.09 MB | +0.0024 |
| c15-bf16-m3 | −28,918 | 1.2891 | +0.0092 | 0.0010 | 9 × | +0.46 MB | +0.0101 |
| c16-fork31 | −1,169,574 | 2.2929 | +1.0129 | 0.0413 | 25 × | +55.04 MB | +1.1034 |

**None of the 16 candidates pays.** The closest is c13 (bf16 scales at 5 mantissa bits), 1.4 × over its
break-even (+9 KB of S); the best per byte among the real savings is the snap7 family, 4–6 × over. The
faithful CPU row screen (job 18344771, 300 C40 documents, 12 cores × 22 min for all 17 weight sets
plus 4 controls) reproduces every GPU ΔCE within −6 % … +12 % and gives the same ranking and the same verdict for every
candidate; it is good enough to pre-screen weight edits on CPU before a GPU slot is spent.

* **Lossless recoding of the container is worth at most tens of KB per copy.** The shipped coder is
  11 KB above the static entropy of its own contexts; even an oracle per-row table would save 67 KB per
  copy (section 1.2); thomas-lanning's rANS work gets −14.6 KB per copy at +2 KB of decoder. A small,
  safe gain (≲ 50 KB of S); not worth GPU time, cheap to finish on CPU if someone needs filler work.
* **Lossy changes without retraining do not pay.** On the GPU screen (table above) and on the faithful CPU
  screen every candidate is above its break-even, most by one to two orders of magnitude; the best real
  saving (snap7) is 4–6 × over. A model trained with QAT under a size term has no "free" weights left at its own
  operating point; the size–error curves of section 3 measure the weights, and the loss grows much
  faster than the weight error.
* **cmix-neif-3.1's −2.42 MB of S is not real.** 97 % of its container saving comes from changing 47.5 %
  of the weights without retraining (section 2.1), and that costs +1.013 bits/token on the GPU screen
  (+1.10 on the row screen). By the proxy that is about +57 MB of payload against −2.34 MB of weights
  (two copies), net ΔS ≈ +55 MB. Its new coder is worth ~40 KB per copy and could be taken over losslessly if we
  ever adopt its grid.
* **What is worth taking further is the grid, with training.** The 7-value grid {0, ±2, ±4, ±7}
  (snap7) is the cheapest change per byte (−617 KB per copy, −1.23 MB of S, at +0.0957 bits/token on
  the GPU screen against a break-even of 0.0218; net proxy ΔS +4.2 MB). A QAT fine-tune that projects
  onto this grid (or a size term that pushes harder toward it) would have to recover about 77 % of that
  loss to break even, and more to gain anything;
  whether it can is a question for slot 01's trainer (GPU), not for post-hoc tools. Rounding the bf16
  scales to 5 mantissa bits (c13) is 1.4 × over break-even (+9 KB of S) and could save at most 11 KB per
  copy: not worth a slot.

### 5.2 Cross-document context (lever E)

* **The ceiling on "more context" is real but moderate.** 36.9 % of scored positions see fewer than
  2,048 rows; carrying the last 1,024 / 2,048 rows of the previous document over would fill the
  window for 15.9 / 28.4 points of them and raise the mean fill from 81 % to 94.5 % / 97 %. Almost
  empty windows (< 256 rows) are only 2.3 % of positions, so the "cold start" itself is not where the
  bits are; the lever is about *longer* context for the third of positions in short and medium documents
  (census, disambiguation and calendar pages most).
* **The related content is mostly not in the tail.** The embedding order does place related pages
  together (rare word types: 13 × more likely to occur in the previous page than in a random one), but
  the last 1,024 bytes of the previous page show only 4.2 points more of a page's new types than any
  page's tail would (2.8 points, ≈ 0.29 M tokens over the stream, for rare types). Even at a generous
  10 bits saved per such token, that is ≈ 0.37 MB — an upper-end guess for the "related tail" part of
  lever E, before what SEMCACHE (kNN over earlier states) already captures. The whole previous page
  holds 2.6 × as many of the rare types as its tail; a carry-over that selects from the previous
  document (keywords, title, link targets — as a prompt, like the existing inserted rows) rather than
  its last rows is the variant with more headroom.
* **It needs training.** Feeding the previous tail to the shipped model makes it 0.005–0.007
  bits/token worse (section 4.2): the model relies on the reset. Any test of lever E is a fine-tune with
  carry-over (GPU), compared with a fine-tune of equal length without it. With the numbers above I
  would expect a gain at the low end of the 0–1 MB in `strategy.md` (≲ 0.3–0.5 MB), and I would test the
  "selected prompt from the previous document" variant before the plain tail carry-over.

### 5.3 Word-level units (backlog)

* One row per dictionary code removes 16.6 % of the transformer's rows; folding case marks and the
  space before a word, 24 % / 41 % (section 4.1). That is a run-time lever (D), not a bits lever by
  itself: it needs a new token set, a new package and training from scratch, and its value is the
  time it frees (−17 % to −41 % of the transformer's per-row cost) multiplied by slot 02's KB per
  CPU-hour of whatever gets that time. Not a first move.

## 6. Not done / open

* **Lossless recodings not rebuilt**: thomas-lanning's rANS containers (only hashes in its repository)
  and 3.1's coder applied to 2.0 weights. Both bounded by section 1.2 (≤ 67 KB per copy).
* **qat-snap's shipped container** cannot be reproduced from the published tool (section 2.1); not
  needed for any decision here.
* **No loss-aware or per-row pruning candidate**: section 3.1 shows the per-tensor magnitude criterion
  hits q/k projections and input tables; a criterion restricted to the MLPs or driven by the row screen
  (CPU) was not built. Given snap7's 4–6 × gap, I do not expect it to pay without retraining either.
* **Bits per row class not measured**: how many of today's bits sit in the rows a word-level tokenizer
  would remove (code continuation bytes, spaces, case marks). `row_ce` can do it cheaply on CPU if it
  writes per-row costs; this would turn the time bound of 4.1 into a bits statement.
* **Lever E is bounded, not measured.** Missing: (a) per-position CE by context length on the full
  package with the model trained *with* carry-over (GPU fine-tune); (b) the "selected prompt from the
  previous document" variant; (c) how much of the related-page information SEMCACHE already
  delivers (an L1 ablation with SEMCACHE off on article ranges with and without a related neighbour).
* **Word-type overlap is crude**: pages, not documents (the merged redirect run is excluded); tails in
  stream bytes, not fed rows (≈ 1.11 fed rows per stream byte of the text zones); dictionary words only; one random draw
  (seed 1).
* **Screens are samples**: the row screen is 300 C40 documents, primary head only (no fast-weight head,
  no mixer; thomas-lanning measured real coder bytes ≈ 0.75 × the head's estimate); the GPU screen is
  the C40 package (first 40 MB of the stream: text start, redirect block, ~20 MB of articles). Both
  rank candidates; neither gives full-stream values. The stream screen (`stream_ce`, fixed order-0 prior)
  should not be used.
