# Slot 04 — the quantisation gap

_Status 2026-11-20T02:00Z. Code: branch `exp/04-qgap` (worktree `$HP_WORK/wt/04-qgap`), `harness/gpu/qgap/`.
Every number names the job that produced it; "pilot" = C40 probe package or a C40-memorised model, not full-stream
evidence; "not measured" means exactly that._

## Summary (2026-11-20T21:30Z)
* **Where the gap lives.** On the deployed model int8 activations are free (switching them off costs +0.0030). Before
  QAT, weight quantisation of our float parent costs +0.195 bits/token vs +0.033 for activations. Upstream's 0.060
  "gap" = un-cooled QAT parent (+0.032) + QAT with the size term (+0.028); QAT-phase vs fp32 arithmetic is 0.00027.
* **QAT from our parents (full package, strict eval + exact NP2 bytes; proxy ΔS vs shipped, negative = better):**
  5 epochs best +275 KB; 20 epochs λ ×1/×2/×3 +322 / −11 / +218 KB (fit: optimum λ ≈ 4.9e-9, ≈ −20 KB); 40 epochs at
  λ ×2 +54 KB (no gain from length at matched bytes); **from parent2 (bf16 1.344953 = upstream's cooled b2) λ ×2:
  −33 KB** (parent effect after QAT ≈ −30 KB, ~20 % of its bf16 gain). λ bracket from parent2 running (p2l15x, p2l26x).
* **From the shipped point:** 5 more QAT epochs at λ ×1/×2/×3: +200 / +51 / +122 KB: shipped is converged.
* **Quantiser changes:** PTQ screen: per-tensor Fisher step allocation −0.07…−0.16 bits/token vs per-row MSE steps
  (non-uniform 16-level codebooks no better; wider grids not deployable). In QAT the corresponding change (size gradient
  on the row scales, c1_rate_v2s) is **worse** (+588 / +1,644 KB): it refills the odd codes (|q|=1 0.06 % → 37 %) but a
  bigger row step coarsens every weight, while upstream's weight-level size term coarsens only the weights the task does
  not need. First version collapsed (unnormalised scale gradient; 47 GPU-h lost; fixed with LSQ normalisation).
* **H1 (±15 grid):** buys 0.023 bits/token at λ 2.7e-9 for ~1 MB more codes (+1.7 MB net, estimated); not deployable.
* **Tooling:** NP2 writer K cap (`export/np2_kfix.py`, byte-identical when upstream works; engine loader untested);
  order-0 entropy is not a byte estimate; NP2 = v5 − 22–23 KB; watcher sidecar + occupancy in every arm.

## 0. The gap, restated from upstream's records
Upstream's chain (`chain/results/*.json`, full package, in-sample): b2 (cooled bf16) **1.34497** → b3 (400 more bf16
epochs at *constant* LR, the actual QAT parent) **1.37739** → QAT 96 epochs (cosine 1→0.025, λ 2.7e-9) 1.43433 @32,
1.41981 @64, **1.40948 @96** (QAT-phase numerics) → "fp32" stage (16 epochs at lr 1e-7, i.e. effectively an
evaluation in fp32) **1.40507**. So the 0.060 "gap" to 1.345 contains: the uncooled parent (+0.032, b2→b3), QAT +
size term from that parent (+0.028), and possibly arithmetic (QAT-phase vs fp32, 0.0044 upstream; 0.00027 on C40 here).

## 1. H3 on the shipped weights (measured, C40, job 18347610, 0.84 GPU-h)
`qeval.py` = upstream's model + evaluation with switchable quantizers. Strict reproduces 1.2799615374130344 exactly.

| configuration (shipped weights) | bits/token (C40) | Δ vs strict |
|---|---:|---:|
| strict: int4 weights, int8 activations, fp32 | 1.279962 | — |
| weight quantizers off (float = the de-quantized grid values) | 1.279962 | 0 (weights are on the grid) |
| **activation quantizers off** (fp32) | 1.282969 | **+0.0030** |
| QAT-phase numerics (bf16 activations, int4/int8) | 1.280236 | +0.00027 |
| bf16, no quantizers (= the bf16 eval of `warm_bf16.tch`, identical digits) | 1.283245 | +0.0033 |

One activation group off at a time (half the documents, reference 1.297131): attention q/k/v/o projections +0.0017,
embedding/prior/unembedding +0.0014, mlp down +0.0002, mlp up −0.0001, gate projections −0.00002, q/k/v −0.00006.
Full package (lead, train-a stage 1): bf16 of the de-quantized weights 1.408913 vs strict 1.405072 (+0.0038).

**Reading:** on the deployed model int8 activations are free (removing them *hurts*: the weights are co-adapted).
For the shipped weights the weight/activation split is degenerate (the weights *are* the grid). The real
decomposition needs a float parent: queued (section 3).

## 2. Facts that bear on H1 / H2
* **Shipped code distribution** (`strict.tch`, 9,227,344 live codes): |q|=1 0.24 %, |q|=3 6.2 %, |q|=2 34.3 %,
  |q|=4 13.3 %, 0 25.9 %, **|q|=7 9.7 %** (−7: 451 k vs −6: 212 k). A pile-up at the clamp (supports H1's premise that
  the ±7 clamp binds) and an effectively coarser grid in the bulk (odd levels near zero almost empty: the size term
  moved weights to even codes). Order-0 entropy 3.2007 bits/weight (3.692 MB).
* **Engine feasibility of |q| > 7** (code reading, `compressor/src/tf1/`): not deployable as is. Container: the NP2
  writer silently switches a tensor with any |q| > 7 to raw bytes (+3,162 B for one wide row of `blocks.0.mlp.up`, CPU
  job 18347685); the C++ reader has no such decoding path (`weights_io_compressed.cpp:636,711`). Kernels: dense sites
  with d_in=192 sum 6 `vpmaddubsw` chunks in int16 (worst case 21,420 at |w|≤7; wraps at |w|≥15 → widen every 4
  chunks); sparse mlp.down/prior store nibbles `w+7` (`qmat.h:141-152`). Estimated slowdown +15–25 % on dense sites,
  +35–45 % on sparse ones for ±15 (inference, unmeasured). Cheaper variant if needed: an outlier side-list (COO deltas).
  **H1 is only worth building if a QAT arm shows a clear gain at matched bytes.**
* **PTQ pilot (C40-memorised parent from slot 05; NOT representative):** fp32 float 0.526; int4 per-row max scale
  2.184, MSE scale 1.899 (1 % clipped), ±15 grid 1.094, ±31 grid 0.709 (bits/token). Unclipped wide grid at the 7-grid's
  step: 1.874 at 3.706 bits/weight; coarser 1.25× step 2.417 at 3.390 ⇒ interpolated ≈1.94 at 3.668 bits/weight vs
  1.899 for the clipped MSE 7-grid: **at matched entropy, clipping wins in PTQ** (against H1). Activation PTQ with
  upstream's `scaled_mean` init is bad: shipped weights with calibrated (64 micro-batches) instead of learned
  activation scales 1.8188 vs 1.2800 (s21) — cause (init rule vs a bug) being checked by `s22-calib-diag`.
* **Order-0 code entropy is not a usable size estimate** at the 10-KB level: shipped 3.692 MB est. vs 3,744,629 B;
  a C40 QAT model 4.136 MB est. vs 4,093,099 B. Arms are scored with real exports (`export/tch_to_container.sh`,
  byte-identical on the shipped weights).

## 3. Running / queued (all after train-a 18347541 via `afterany`; account 2026-259)
| job | what | GPU | est. GPU-h |
|---|---|---|---:|
| 18347925 | real-parent PTQ decomposition on C40 (`variants/c40-h3b.txt`): float, int4 max/MSE, ±15/±31, unclipped grid sweep, activations calibrated vs shipped learned scales, scale diagnostic | 1 | 0.5 |
| 18347765 | QAT arm **ctl**: grid ±7, λ 2.7e-9 (upstream) | 1 | 6 |
| 18347766 | QAT arm **l0**: λ 0 (no size term) — CE cost of the size pressure | 1 | 6 |
| 18347767 | QAT arm **l3x**: λ 8.1e-9 (H2) | 1 | 6 |
| 18347768 | QAT arm **h1q15**: grid ±15 with the control's start scales (H1) | 1 | 6.3 |
| 18347912–915 | CPU exports of the four arms' final models (afterok) | CPU | — |

**Arm design.** Each arm = upstream's `chain/06_qat.json` (rx7r, lr 5e-4, `cosine_exact` 1→0.025 over the arm's
updates, fakequant, C1 size term with upstream's export rules, optimizer moments carried from the parent's `opt.pt`),
changed only in: init (parent = `runs/l0-train-a/recovery/ende/model.tch`, lifted by upstream's `mlp_lift.py`), mixed
(uniform grid file instead of the Fisher allocation, which gave 7 to 99.75 % of rows), **5 epochs** (upstream 96;
budget), activation-scale init 64 batches (upstream 256; same in all arms), and the arm variable. All arms share the
data order (seed-0 permutations); the start state is the same up to GPU nondeterminism of the scale init, except
h1q15, which gets the control's scales grafted so it differs from ctl only in the clamp. 1 GPU per arm (8 micro-batches
accumulated = upstream's optimizer batch). At the end: QAT-phase eval (rx7r), strict fp32 eval (`qeval.py`, mixed grid),
NP2 export (CPU). Upstream's 16-epoch fp32 stage is replaced by the strict evaluation; the ctl arm's QAT-phase vs strict
pair tells whether that stage was worth anything.

**How to read.** `$HP_WORK/runs/04-qgap/full/arms/<arm>/report.json` (`qarm_report.py <arm> <ctl>` adds ΔCE, ΔC and
the proxy); container bytes in `<arm>/export/CONTAINER`. Proxy ΔS = 0.93·ΔCE·487,298,491/8 + 2·ΔC: one bit/token of
CE = 56.65 MB of S, so 100 KB of container is worth 0.0035 bits/token. H2 verdict: l3x beats ctl if
ΔS(l3x − ctl) < 0 with real ΔC; l0 gives the slope's other side. H1 verdict: h1q15's ΔCE vs ctl, converted at the
C1/entropy byte delta (its export is not deployable), must exceed the engine's time cost before anything is built.
Caveat: 5 epochs is 1/19 of upstream's QAT; effects of λ act through slow weight migration, so a short arm
*underestimates* λ's byte effect — use the C1 proxy curve in `report.json` to see whether bytes are still falling.

## 4. Commands
```bash
cd $HP_WORK/wt/04-qgap; source harness/env.sh
bash harness/gpu/qgap/bind04.sh <slot> qgap/h3.sh   harness/gpu/qgap/envs/<x>.env    # eval lists
bash harness/gpu/qgap/bind04.sh <slot> qgap/qarm.sh harness/gpu/qgap/envs/<x>.env    # one QAT arm (resumable)
sbatch -A $HP_ACCOUNT --gpus=1 -t 10:00:00 -J hp-gpu-04-<x> --export=ALL,SLOT=<slot> $HP_REPO/harness/slurm/gpu_slot.sbatch
sbatch harness/gpu/qgap/export/export_arm.sbatch $HP_WORK/runs/04-qgap/full/arms/<arm>            # CPU, ~11 min
$HP_PY harness/gpu/qgap/qarm_report.py $HP_WORK/runs/04-qgap/full/arms/l3x $HP_WORK/runs/04-qgap/full/arms/ctl
```

## 5. GPU ledger (A100-40GB, account 2026-259)
| job | purpose | GPU-h |
|---|---|---:|
| 18347610 | H3 shipped decomposition + C40 pilot PTQ (27 evals) | 0.84 |
| 18347627 | qarm.sh validation, ctl, C40, 2 epochs | 0.31 |
| 18347628 | qarm.sh validation, grid-15 graft arm, C40 | 0.33 |
| **total so far** | | **1.48** |
| queued | 18347925 + four arms | ≈ 25 |
