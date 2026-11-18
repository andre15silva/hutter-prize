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
| 18344596 | `q4_dump.sbatch`: fed rows of the whole stream (upstream "dump run") | 2 × hours |

Total well under 10 core-hours apart from the dump run.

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
* SCREEN31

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

| id | family | parameter | container bytes | Δ bytes | rel. error | weights changed | CPU screen Δ bits/byte |
|---|---|---:|---:|---:|---:|---:|---:|
SCREENTABLE

SCREENNOTE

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

ROWSUNITS

### 4.2 Documents and context

DOCSECTION

---

## 5. What this implies (judgement, not measurement)

IMPLIES

## 6. Not done / open

OPEN
