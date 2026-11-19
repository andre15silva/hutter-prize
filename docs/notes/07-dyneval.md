# Slot 07 — test-time training (dynamic evaluation) of the transformer during coding

_Status 2026-11-19 10:00Z (rounds 1–3 done; verdict: negative). Code: branch `exp/07-dyneval` (worktree `$HP_WORK/wt/07-dyneval`),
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

**In one paragraph.** Online adaptation of the deployed model's float parts helps, but very little: the best rule
(per-row gains of all 155 quantised sites, Adam 3e-4, full gradient after every 16384-row chunk) levels off at
**−0.0020…−0.0025 bits/token** after ~10 M rows of article text (32 M-row slice, job 18354521). Its only CPU-affordable
form (gradient on 1/16 of the rows) reaches −0.0006. A float unembedding delta (cheap: ~1.4–2.7 CPU-h) levels off at
−0.0011, but three quarters of that disappear next to the coder's existing fast-weight head. Nothing comes near the
~85 KB/h needed to beat the fxcm-in-text hours (best: **≤ 15 KB/h**, projection). Cause, most likely: the coder
codes the data the model was trained on for hundreds of epochs (in-sample), so there is little systematic drift for
a few float parameters to follow, unlike the held-out setting in which dynamic evaluation is known to give several %.

### 2.1 Round 1: 22 variants on two 2 M-row slices (jobs 18353671 A19, 18353672 B150)
Frozen: A19 1.394890 (1,918,387 scored), B150 1.631684 (1,905,542). dyneval's loss path = rx3a's forward exactly
(relative difference 0.0) on the first chunk of each slice. ΔCE in bits/token (A19 / B150):

| adapted (params) | rule | ΔCE A19 | ΔCE B150 |
|---|---|---:|---:|
| per-row gains, all sites (37,648) | Adam 1e-4 | −0.00033 | −0.00026 |
| per-row gains, all sites | Adam 1e-3 | **−0.00079** | −0.00038 |
| unembedding delta dU (39,936) | Adam 1e-4 | −0.00037 | −0.00029 |
| unembedding delta | Adam 1e-3 | −0.00002 | +0.00036 |
| LoRA r4, top-4 MLP-down + attn-out (25,600) | Adam 1e-3 | −0.00023 | −0.00013 |
| top-4 layers: gains + biases + float params, + head (30,393) | Adam 1e-4 | −0.00017 | −0.00014 |
| per-row biases, all sites | Adam 1e-4 / 1e-3 | +0.00016 / +0.0105 | +0.00034 / +0.0120 |
| KDA + AttnRes + prior-mixing float params (44,196) | Adam 1e-4 / 1e-3 | +0.00001 / +0.0095 | +0.00021 / +0.0109 |
| head only: logit bias + unembedding gains + plm (608) | Adam 1e-3 / 1e-2 / 1e-1 | +0.00002 / +0.0031 / +0.23 | +0.00007 / +0.0034 / +0.17 |
| everything (119,700) | Adam 1e-4 | +0.00029 | +0.00066 |
| everything, 4096-row chunks | Adam 1e-4 | +0.0015 | +0.0019 |
| everything, within-document pieces | Adam 1e-4 | +0.0005 | +0.0011 |
| everything, gradient on 1/8 of positions | Adam 1e-4 | +0.0032 | +0.0034 |

Smaller chunks, within-document updates and subsampled gradients all make things *worse* (noisier steps).
Packing noise: the frozen model in 4096-row chunks differs by +0.000026 / −0.000011 (the floor for totals).

### 2.2 Round 2 (jobs 18354139: 8 M rows from A19; 18354140: B150)
8 M rows (frozen 1.314609): gains 3e-4 **−0.00123** (halves −0.00090/−0.00157), gains 1e-4 −0.00069, udelta 1e-4
−0.00059, udelta 3e-5 −0.00032, LoRA 3e-4 −0.00040, gains 3e-5 with gradient on 1/16 −0.00005.
B150: gains 3e-5 −0.00017, 3e-4 −0.00053, 1e-3 with decay 1e-2 toward the start −0.00070, SGD (lr 1, clip 1) −0.00020,
everything at 1e-5 −0.00020, udelta 3e-4 −0.00033, 3e-5 −0.00014, LoRA 3e-4 −0.00012.

### 2.3 Round 3: 32 M rows from A19 (job 18354521; stream ≈ 19–50 M, 29,986,865 scored; frozen 1.426510)
| rule | ΔCE | ΔCE per eighth of the slice (≈ 3.75 M scored each) |
|---|---:|---|
| gains, all sites, Adam 3e-4, every row | **−0.00192** | −0.00083 −0.00163 −0.00199 −0.00199 −0.00201 −0.00220 −0.00231 −0.00247 |
| udelta, Adam 1e-4, every row | −0.00093 | −0.00046 −0.00073 −0.00094 −0.00096 −0.00109 −0.00105 −0.00112 −0.00108 |
| gains, Adam 1e-4, gradient on 1/16 of rows | −0.00035 | −0.00008 −0.00023 −0.00025 −0.00038 −0.00032 −0.00049 −0.00047 −0.00060 |
| gains, Adam 3e-4, gradient on 1/16 of rows | +0.00015 | (worse) |

The gains settle within the first ~10 M rows and then creep up slowly (−0.0020 → −0.0025 over the next 20 M rows).

### 2.4 Next to the coder's fast-weight head (CPU replay, jobs 18354154 / 18354155)
`fwsim.py` replays `fw_apply / fw_head / fw_update` of `model_opt.cpp` (top-32 relu² codes of MLPs 12–15, NLMS step
with per-feature RMS preconditioning, kappa schedule at the slice's update count) on the frozen model's captured
inputs; dW starts at zero, first 20 % of each slice excluded. Additivity proxy: best static linear mixture
a·p_main + (1−a)·p_fw. Replayed head alone 1.4329 vs main 1.4267, mixture 1.4217 (A19; B150 1.6519 / 1.6428 /
1.6378): **the fast-weight head is worth ≈ −0.005 bits/token in this proxy** (plausible against its ~0.48 MB).
* udelta 1e-4: −0.00044 alone → **−0.00011** in the mixture (A19), −0.00032 → −0.00008 (B150): mostly redundant.
* gains on all sites 1e-3: −0.0010 → −0.0011 (A19), −0.0004 → −0.0008 (B150): survive, but the proxy keeps the
  fast-weight head on the frozen model's x (in deployment it would see the adapted model's x) and has a diversity
  floor: the frozen model re-run in 4096-row chunks "gains" −0.00014 in the mixture, because per-row log p of the
  GPU strict path differs between packings by up to 1.4 nats (median 0, 90th percentile 0.03; totals agree to
  2.6e-5 bits/token). Mixed differences below ~2e-4 are noise.

### 2.5 Exchange rate (projection)
ΔS = 0.93 · ΔCE · 487,298,491 / 8 (56.65 KB per mbit/token), with the late-window ΔCE of the 32 M slice taken as the
full-stream value (generous: early articles; later zones untested):

| rule | ΔCE (full stream, proj.) | ΔS | CPU h (proj., §3) | KB/h |
|---|---:|---:|---:|---:|
| gains, all sites, full gradient every row | −0.0025 | −140 KB | 47–95 | **1.5–3** |
| gains, all sites, gradient on 1/16 of rows (local, batched) | −0.0006…−0.0008 | −35…−45 KB | 3.0–5.9 | **6–15** |
| unembedding delta, every row | −0.0011 (alone) / ~−0.0003 next to the fw head | −62 / ~−17 KB | 1.4–2.7 | 23–46 alone, **6–12** next to the fw head |
| gains, zero-cost ceiling | −0.0025 | −140 KB | would need ≤ 1.65 h to reach 85 KB/h | — |

**None beats ~85 KB/h, let alone 150 KB/h.** To clear 85 KB/h the all-site gain rule would need ≥ 30× less CPU than
a full backward while keeping its gain; the 1/16-gradient form already loses ~70 % of it (and the GPU gradient is the
full one through the context; a local CPU gradient can only be weaker).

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
| 18353671 | round 1, slice A19 (22 variants + capture) | 0.51 |
| 18353672 | round 1, slice B150 | 0.51 |
| 18354139 | round 2, 8 M rows from A19 | 0.50 |
| 18354140 | round 2, B150 lower lr / decay / SGD | 0.30 |
| 18354521 | round 3, 32 M rows from A19 | 1.23 |
| **total** | | **3.05** |

CPU: 18354154 / 18354155 (fast-weight replay, 2 cores × 5 min). Captures (3 GB each) in
`$HP_WORK/runs/07-dyneval/p1/{A19,B150}/capture.capture.npz`.

## 6. Commands
```bash
cd $HP_WORK/wt/07-dyneval; source harness/env.sh
sbatch -A $HP_ACCOUNT -t 01:15:00 -J hp-gpu-07-<x> --export=ALL,PLAN=<plans/*.json>,TAG=<run dir> harness/gpu/dyneval/dyneval.sbatch
sbatch -A $HP_ACCOUNT --export=ALL,SLICEDIR=$HP_WORK/runs/07-dyneval/p1/A19,T0=21000000 harness/gpu/dyneval/fwsim.sbatch
$HP_PY harness/gpu/dyneval/analyze.py $HP_WORK/runs/07-dyneval/p{1,2,3}      # -> results/07/table.tsv on the branch
```

## 7. What would change the verdict / next
* **Out-of-sample text** is where dynamic evaluation is known to pay; here the coder codes its own training data. If
  a future model is trained on less than the whole stream (or the stream is coded before the weights see it), rerun
  §2.3 on the held-out part.
* Later zones (articles 2, calendar, census pages) are untested; the in-sample argument applies to them equally.
* Cheap direction not tried: adapt the fast-weight head's own hyper-parameters (kappa schedule, top-k, preconditioner),
  since udelta's gain is already mostly captured there — that is a CPU/L1 experiment, not a GPU one.
* Not recommended: deep backward on the CPU (§3: tens of hours) or any of the head-only / bias / KDA-parameter rules
  (they hurt).

