# Slot 07 — test-time training (dynamic evaluation) of the transformer during coding

_Status 2026-11-19 (in progress). Code: branch `exp/07-dyneval` (worktree `$HP_WORK/wt/07-dyneval`),
`harness/gpu/dyneval/`. Every number names the job that produced it; "projection" marks anything not measured._

## 0. The question
Spend run time instead of weight bytes: let the transformer keep learning while it codes. How many bits/token
does online adaptation of the float parts of the deployed (int4/int8) model save on the real stream, and what
does the update cost on the reference CPU? Answer format: KB of S per CPU-hour, compared with ~85 KB/h (fxcm-in-text
hours, slot 06) and ~150 KB/h (context-model bank).

## 1. Method (GPU simulation, L0-style)
* **Model:** upstream's strict evaluation model (`rx3a.build_model`, `chain/00_start_arch.json` + window 2048, phase
  fp32) loaded strictly from the shipped strict state (`neif2-shipped/strict.tch`: int4 weight rows, int8 activations,
  fp32 arithmetic). All model parameters are frozen.
* **Stream order, score-then-update:** a slice of the full package (consecutive documents from a given row) is cut,
  in stream order, into chunks of whole documents of at most K rows (a longer document is a chunk of its own; with
  `split` it is scored and trained in K-row pieces, the prefix recomputed with the current parameters). Each chunk is
  scored with the current parameters, then the adapted parameters take one optimizer step on that chunk's loss. This
  is exactly the information an online coder has (documents are independent in the model, as in training and in the
  coder; parameters change only between chunks).
* **What adapts (float only, deployable without touching the int4 codes):**
  per-output-row **gains** of the quantised sites (= the engine's folded fp32 row scale `fold[o]`) and **biases**;
  the **KDA float parameters** (dt_bias, decay, q/k/v short convolutions, beta projection, output-norm gain — the
  engine keeps them as fp32 in the weight stream); the **AttnRes queries** (q_mix, q_mlp, q_final); the
  **prior-mixing head** (`plm_w`); a **logit bias**; a float **unembedding delta** dU (V×D); **LoRA** r=4 on the top
  four layers' MLP down and attention output projections.
* **Update rules:** Adam (b1 0.9, b2 0.999) / SGD / sign-momentum, optional decay toward the start values; gradient
  from all scored positions of the chunk or every `ge`-th one.
* **Slices:** A19 = 2,017,613 rows from document 3847 (stream position 19.0 M, the start of "articles 1");
  B150 = 2 M rows from document 39019 (stream position 150 M, mid "articles 1").
* **Check:** dyneval's loss path is compared with rx3a's forward on the first chunk of every slice.

## 2. Results
(pending: jobs 18353671 / 18353672)

## 3. CPU cost model (projection)
Transformer forward = 26.5 h of the 49.18-h run (slot 02) over 543.8 M rows (487.3 M scored), ≈ 175 µs per row.
* head-level (logit bias, unembedding row gains, prior-mixing head): O(V + D) per graded row: 0.02–0.1 h.
* unembedding delta: one float V×D GEMV per row (dU = 160 KB, L2-resident) + a rank-1 update per graded row,
  ≈ 5 µs per pass and row: 0.7–1.4 h × (1 + 1/ge). For scale: the existing fast-weight head (a heavier float V×D pass
  per read row) costs 3.0 h (slot 02).
* deep (side parameters in L_c of 16 layers): local gradient (no back-propagation into other rows' states), batched
  over the chunk as GEMMs, backward per row and layer = CB × forward with CB 2–4 (float products against int4
  weights instead of int8 ones): CB · (L_c/16) · 26.5 h · 0.896 / ge. All 16 layers, every row: 47–95 h (impossible);
  ge = 16: 3.0–5.9 h; ge = 32: 1.5–3.0 h.
* The GPU gradient is the full one (through attention and KDA into the context). For head-level variants and the
  unembedding delta it equals the local one; for deep variants the GPU number is an upper bound on what a local CPU
  rule gets.

## 4. What deployment would need (reading, not built)
* Bit-exactness: the update reads only coded tokens and the coder's own activations; compressor and decompressor run
  the same binary, so a fixed-order float update (no threads, no data-dependent reduction order) is reproducible —
  the fast-weight head already relies on exactly this. No integer arithmetic is required.
* Where the parameters live: gains multiply `fold[o]` (per site, fp32, outside the int4 nibbles); biases are new fp32
  arrays added in the epilogues; KDA float parameters sit in the weight stream (`beta_w`, `conv_*`, `dt_bias`, `gn_w`);
  `plm_w`, `ar_q_*` are fp32 members of `OptModel`.
* Deep variants need a backward pass the engine does not have (transposed int4 access; the arenas are laid out for
  the forward stream) and the activations of the graded rows of a chunk (~200 KB per row over 16 layers; RSS is at
  9.77 of 10 GiB), or per-row immediate updates (GEMV backward, memory-bound).

## 5. GPU ledger (A100-40GB, account 2026-259)
| job | purpose | GPU-h |
|---|---|---:|
| 18353671 | pilot sweep, slice A19 (23 variants + capture) | pending |
| 18353672 | pilot sweep, slice B150 | pending |
