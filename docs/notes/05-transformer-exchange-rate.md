# Slot 05 — The transformer's exchange rate: bytes of S per CPU-hour of MLP width

_Status 2026-11-18 19:00Z. Code: branch `exp/05-growth` (worktree `$HP_WORK/wt/05-growth`),
directory `harness/gpu/growth/`. Every number names the job or computation that produced it; "pilot" = C40 probe
package (first 40 MB of the stream, 23.8 M scored positions), not full-stream evidence._

## 0. The question and the answer format

The transformer takes ~26.5 of the 49.18 run-time hours (slot 02); the context-model bank buys ~150 KB of S per
CPU-hour. The decision variable is

    V = −ΔS_net / Δh     (bytes of S per CPU-hour of transformer capacity)
    ΔS_net = 0.93 · ΔCE[bits/token] · 487,298,491 / 8  +  2 · ΔC     (proxy slope from beehive's records)

measured for a change of the MLP width d_mlp by Δu units in each of the 16 layers. Growth (Δu > 0) pays against the
context models when V > 150 KB/h; shrinking (Δu < 0) pays when V < 150 KB/h (the removed hours bought less than the
context models would), and outright when ΔS_net < 0.

## Summary (state 2026-11-18 19:00Z)

* **Built and verified.** `harness/gpu/growth/` on `exp/05-growth`: function-preserving widening, Fisher-saliency
  pruning and mid-run grafting of training states (`mlp_resize.py`), saliency/density measurement (`fisher_units.py`), a
  resumable matched-arm GPU script (`arm.sh`, env files in `arms/`), curve and exchange-rate analysis (`arm_curve.py`,
  `exchange.py`). **Widening is bit-exact on GPU** (bf16 and strict int4 evaluation identical to 16 digits, job
  18346388). `d_mlp` is a trainer config knob; the C++ engine hard-codes 1024 and its fast-weight head caps
  d_mlp at 1,248 (section 6).
* **Prices.** One MLP unit in all 16 layers costs ≈ 4,980 B of S in weights (3.20 bits/weight measured) and
  33–46 s of run time (MLP = 62 % of the 15.3 h of matmuls; new units turned out *more* active than old ones).
  **Break-even against the context models' 150 KB/h: |ΔCE| ≈ 0.029–0.031 bits/token for ±256 units** (2 % of CE).
* **Training cost by width is flat**: ×1.027 (1280), ×1.056 (1536), ×0.97 (768) per optimizer step on A100 — a
  full-package arm costs about what the control costs (≈ 32 GPU-h for 60 epochs incl. evaluations).
* **C40 pilots (not full-stream evidence)**: after 60 epochs w1280 −0.101, w1536 −0.189, p768 +0.142 bits/token vs
  the matched control, i.e. V ≈ 1.2–1.4 MB of S per CPU-hour for growth and ≈ 3 MB/h lost by pruning — 8–20× the
  context models' rate. **But C40 is a memorisation regime** (the control alone fell from 1.283 to 0.523 bits/token;
  2.6 scored positions per parameter vs 52 on the full package), so these magnitudes are upper-bound-like and say
  nothing about the full-package size of the effect. They establish mechanics, direction and timescale.
* **The graft shortcut fails as a proxy**: adding the units at epoch 30 of 60 captured only 23 % of the from-start
  gain on C40 (−0.023 vs −0.101). Matched arms must start at epoch 0.
* **Proposal**: two 4-GPU arms on the full package matched to the recovery run, **w1280 and p768**, ≈ 32 + 30
  GPU-h (section 4). Verdict rule: growth pays if ΔCE(w1280) < −0.031, pruning pays if ΔCE(p768) < +0.029
  (exchange.py does the arithmetic with uncertainty). GPU used by this slot: 9.7 GPU-h of the 12 allowed.

## 1. Method

**Function-preserving growth.** `mlp_resize.py widen` appends Δu units to every MLP: new up rows with random directions
at the median row norm of the layer's existing up rows, new down columns **exactly zero**. relu(·)² of any finite
value times 0 is 0, so the network computes the same function in every precision (bf16 training phase and the strict
int4/int8 fp32 phase; per-unit quantiser tensors of new units get scale = max|row|/7, qmax 7). At step 0 the new up
rows receive no gradient (down columns are zero) but the new down columns do (the units are active), so after the first
optimizer step the new units take part. Muon orthogonalises the whole 192×d_mlp update jointly and its
`match_rms_adamw` LR factor grows with √max(dim): the old units of a widened model are therefore trained slightly
differently from the control's — this is part of "the same recipe at another width", not a confound to remove.
**Reverse direction.** `mlp_resize.py prune` keeps the N units per layer with the largest Fisher/Taylor saliency
s_i = Σ_mb (Σ_t g_t,i a_t,i)², computed from parameter gradients alone (Σ_c W_down[c,i]·∂L/∂W_down[c,i] =
Σ_t g_t,i a_t,i) over 128 packed micro-batches of 32,768 positions spread over the package (`fisher_units.py`); the
width stays uniform across layers because d_mlp is one config value.
**Matched arms.** Every arm is upstream's `rx7q.py` with the control's configuration, changed only in name, out, init
(the resized start state) and `overrides.d_mlp` (`arm.sh`). Same loader permutations (seed-0, independent of the
model), same LR plan, same evaluation epochs. In-sample bf16 cross-entropy over every document of the package is the
metric (the coder codes the data it was trained on). The full-package control is the train-a recovery run
(`$HP_WORK/runs/l0-train-a/recovery`, 60 epochs of upstream's b1 plan from the de-quantized shipped weights); an arm
on the full package uses its `cfg.json` as template, so nothing but the width can differ.
**Graft variant** (cheaper): `mlp_resize.py graft` resizes a saved rx7q state (model + Muon/AdamW moments + step) and the
arm resumes the control's own plan from that epoch at the new width (`plan_transition: ["overrides", "init"]`; rx7q
loads `init` strictly before it resumes, so the arm's `init` is the grafted model). It measures capacity added halfway
through the cosine: biased *against* growth (less time to use the new units) and *against* pruning (less time to
recover). The C40 pilot shows how large that bias is (section 2.5): too large to use.
**Depth growth was not built.** In the AttnRes "replace" form (block 2) every sub-layer reads a softmax over block
summaries; an inserted zero-output block adds a source with logit w·rmsnorm(0) = 0, which takes weight from the others,
so it is not function-preserving without changing the mixing; the engine also hard-codes the layer pattern (12-layer
per-row path + 4-layer block path). The MLP holds 67 % of the weights and 62 % of the matmul time, so width is the
knob that prices the trade.

## 2. Evidence (GPU)

### 2.1 Function preservation (job 18346388, 1 A100, C40, `proof.sh`)
Upstream's evaluation (`rx3a.py`, 0 epochs, every document of C40, 23,847,433 scored positions), same job and node:

| state | phase | params | bits/token | Δ vs parent |
|---|---|---:|---:|---:|
| de-quantized shipped weights (`warm_bf16.tch`), d_mlp 1024 | bf16 | 9,285,596 | 1.2832454531902326 | — |
| widened to 1280 (`mlp_resize.py widen`, seed 5) | bf16 | 10,858,460 | 1.2832454531902326 | **0 (bit-identical)** |
| widened to 1536 | bf16 | 12,431,324 | 1.2832454531902326 | **0 (bit-identical)** |
| shipped strict state (`strict.tch`, int4 rows, int8 activations, fp32) | fp32 | 9,325,119 | 1.2799615374130344 | — |
| strict state widened to 1536 (new rows quantised at qmax 7) | fp32 | 12,479,039 | 1.2799615374130344 | **0 (bit-identical)** |

The parent values equal the bring-up's (job 18344762) to the last digit: the evaluation is deterministic, so
"bit-identical" is the strongest possible result, well inside the requested 1e-6 bits/token. CPU checks
(`mlp_resize.py check --build`): strict `load_state_dict` into `rx3.build_model(d_mlp=1280/1536/768)` + `arch.install`,
old units bit-equal, new down columns exactly zero, every non-MLP tensor bit-equal; optimizer-state round trip for the
graft path (`test_resize_cpu.py`: Muon momenta of the MLP padded/sliced, every other moment unchanged, loads into
optimizers built for the new width).

### 2.2 Saliency, activation density, post-hoc pruning (job 18346405, stage `fisher` of pilot p768)
`fisher_units.py` on the de-quantized shipped weights, 128 packed micro-batches of 32,768 positions (4.19 M positions)
from C40, 351 s. (The loader cannot form micro-batches below its 131,072 positions — the longest document has
131,038 rows — so the tool packs whole documents into 32,768-position prefixes; the same attempt in 18346388 at 65,536
failed in the loader.) Per-layer table: `results/05/fisher-c40-shipped-18346405.json` on the branch.
* **Activation density**: relu > 0 for 20.2 % of (position, unit) pairs on average (layers 9.8 %–28.3 %); **nonzero
  int8 code 13.6 %** (6.7 %–20.3 %) using the shipped activation step of each down projection. No dead unit.
  That is ≈ 139 active units per row per layer: the engine's sparse down projection does 14 % of the up projection's
  MACs but takes 38 % of its time (column gather).
* **Saliency is spread out**: the 25 % least salient units carry 2.8 %–12.9 % (mean ≈ 10 %) of each layer's Fisher sum.
* **Post-hoc pruning to 768 by saliency** (no training): 1.2832 → **1.4892 bits/token (+0.206, +16 %)** on C40. For
  comparison slot 03's c11 (25.8 % of units by ‖up‖·‖down‖) cost +1.31 on the same package: the Fisher choice is
  ~6× less damaging, but post hoc it is still 7× the break-even of 0.029: pruning only pays, if at all, *after*
  fine-tuning — which is what the p768 arm measures.

### 2.3 Training throughput and memory by width (job 18346388 `time-bf16-*`; pilots)
Compiled rx7q, 1 A100-40GB, upstream's micro-batch 131,072, median of the last windows of 64 optimizer steps:
**3.142 / 3.226 / 3.317 s per step at d_mlp 1024 / 1280 / 1536 (×1.027 / ×1.056)**; the pilots' whole-run medians give
×1.029 (1280), ×1.057 (1536), **×0.966 (768)**. The MLP is a small part of the GPU training cost (attention, KDA and
the loader dominate), unlike CPU inference. Peak memory in the 60-epoch pilots: 36.4 GB (1024), 38.5 GB (1280), 29.8 GB
(768), **40.4 GB (1536: one CUDA OOM at epoch 39 of 60; `arm.sh` resumed from the epoch-38 state and finished)**.
The loader cannot use a smaller micro-batch (it must hold the longest document, 131,038 rows), so 1536 belongs on
80 GB (`-C fat`) nodes; 1280 fits 40 GB with a 2 GB margin.

### 2.4 C40 pilot arms (jobs 18346403 ctl, 18346404 w1280, 18346405 p768, 18346503 w1536; 1 GPU each, ~2 h)
All arms: 60 epochs of upstream's b1 plan (lr 5e-4, multiplier 0.1 → 1 over 2 %, cosine to 0.025, fastmuon, compiled)
from the de-quantized shipped weights, same seed-0 permutations, evaluations as the recovery run. In-sample bf16
bits/token over every C40 document; ΔCE = arm − control at the same epoch (`results/05/c40-pilot-curves.tsv`,
`c40-pilot-exchange.txt` on the branch):

| epoch | control | ΔCE w1280 | ΔCE w1536 | ΔCE p768 |
|---:|---:|---:|---:|---:|
| 0 | 1.28325 | 0 | 0 | +0.2059 (post hoc) |
| 1 | 1.24753 | +0.0009 | +0.0022 | +0.1240 |
| 2 | 1.21709 | +0.0086 | +0.0099 | +0.0882 |
| 4 | 1.15417 | +0.0068 | +0.0022 | +0.0734 |
| 8 | 1.04351 | −0.0091 | −0.0243 | +0.0800 |
| 16 | 0.88307 | −0.0367 | −0.0705 | +0.0922 |
| 32 | 0.67651 | −0.0745 | −0.1418 | +0.1175 |
| 48 | 0.55007 | −0.0963 | −0.1814 | +0.1370 |
| **60** | **0.52263** | **−0.1011** | **−0.1893** | **+0.1416** |

Activation density of the final models (int8 code ≠ 0): control 0.118, w1280 **0.150**, w1536 **0.177**, p768 0.124
(`results/05/density-c40-*-final.json`): the new units are used *more* than the old ones, so the sparse down projection
of w1280 does 1.59× the control's work (not 1.25×).
Exchange rate on these (proxy with full-stream N, measured nnz, MC over time ±20 %, bits/weight ±0.15, σ_ΔCE 3e-4):
w1280 V ≈ 1,370 KB/h (p10–p90 1,160–1,670; Δh +3.25 h), w1536 ≈ 1,220 KB/h (Δh +6.7 h), p768: the removed 2.3 h
were buying ≈ 2,950 KB/h. **These are C40 numbers**: the control itself fell from 1.283 to 0.523 bits/token — it
memorises 24 M tokens with 9.3 M parameters — and capacity is worth far more in that regime than on 488 M tokens
(where upstream reports that 500 further bf16 epochs "brought almost no gain"). What the pilots do establish:
(1) every mechanism runs end to end (widen, Fisher prune, resume after OOM, eval0, density, analysis); (2) a widened
arm is first *worse* (+0.001…+0.010 at epochs 1–4: the zero-output units are switched on at peak LR and inject
noise), crosses the control at ≈ 200–260 optimizer steps and then pulls away; (3) the effect is monotone and roughly
linear in Δu (w1536 ≈ 1.9 × w1280); (4) ranking is fixed from epoch 8 on, but the *size* keeps growing to the end of
the plan (ΔCE at epoch 16 is 36 %, at epoch 32 74 % of the epoch-60 value): a shorter plan or an early stop is a
ranking proxy, **not** a magnitude proxy.

### 2.5 Graft pilot (job 18347196; the first attempt 18346535 failed in 30 s on a bug, fixed)
The control's epoch-30 milestone (model + Muon/AdamW moments) widened to 1280, resuming the control's own plan for
epochs 31–60 (`PLAN TRANSITION at step 967: ['init', 'overrides']`, LR multiplier continuous at 0.501). ΔCE vs the
control: +0.0220 (epoch 32), −0.0151 (48), **−0.0233 (60)** — 23 % of the from-start arm's −0.1011. The mechanics work
(resizing optimizer state, plan transition), but late growth is a poor estimator of the value of capacity, so the
graft variant is **not** proposed for the decision (it could serve for pruning, where its bias is conservative, but
the from-start p768 arm is cheaper than the bias analysis).


## 3. Pricing a unit: container bytes and inference hours (computed, no GPU)

**Container.** One MLP unit of one layer = 192 up weights + 192 down weights + one bf16 scale of its up row
(down's scales are per output row and do not change). The shipped MLP int4 codes (`strict.tch`, q = round(w/scale),
6,291,456 weights) have an order-0 entropy of **3.20 bits/weight** (other matrices 3.20 as well; fraction of zero
codes 0.256); int4 codes are i.i.d. to 2·10⁻⁴ bits (landscape 7.3), so order 0 is what the coder gets. Hence
ΔC ≈ 16 · Δu · (384 · 3.20 / 8 + 2) = **2,490 B per copy per unit-per-layer** (≈ 4,980 B of S).
Cross-check with slot 03's post-hoc candidates, which removed whole units and re-packed the container: c09 (4.7 % of
units) −102,211 B ⇒ 134 B per unit and copy; c12 (50 %) −1,210,106 B ⇒ 148 B; the estimate is 156 B. The smallest
units are cheaper than average, so for *removal* by saliency the saving is 5–14 % lower than the estimate; for growth
the new units' entropy after QAT with the size term is unknown (the size term can make them cheaper). ±256 units ⇒
±0.64 MB per copy ⇒ **±1.27 MB of S**; +512 ⇒ +2.55 MB of S.

**Hours.** The engine's MLP up projection is dense (`opt/qmat_dense.cpp run_g8<6>`, cost ∝ d_mlp · 192) and fused
with relu² + int8 quantisation and the index list of active units; the down projection is a sparse int8 × int4
column gather over the active units only (`opt/qmat_sparse.cpp:274-296`, cost ∝ nnz). The transformer's own rdtsc
site profile (slot 02, job 18344878, per-row path of layers 0–11) puts "mlp up + relu2q" at 18.6 % and "mlp down
spmv" at 7.1 % of instrumented time, all int4×int8 matmul sites at 41.3 %. So the MLP is 62.2 % of matmul time
(45.0 % up, 17.2 % down), and with slot 02's 15.3 h of matmuls (perf, job 18344740, scaled to 49.18 h):
**T_up ≈ 6.9 h, T_down ≈ 2.6 h**, i.e. ≈ 9.3 mh = **33 s of run time per unit-per-layer** when new units are as
active as old ones; with the measured activity of trained new units (C40 w1280: nnz ×1.59 for width ×1.25) it is
≈ 46 s (+3.25 h for +256 units). `exchange.py` uses the measured nnz ratio of the two final models when both have a
`final_density.npz.json` (arm.sh writes it). Assumptions: layers 12–15 (the "zblock" path, 18.1 % of instrumented time, not split by site)
have the same composition as each group of four layers in 0–11 (they have the same shapes; the blocked path batches
the up projection over up to 16 rows, so if anything the up share there is smaller); per-call overheads scale with
the work. Error ±20 %. Shape-only cross-check: per row and layer the MLP does 196,608 up MACs + 196,608 × 0.136 (int8 density,
section 2.2) = 26,700 down MACs; the other matrices average 172,464 MACs per layer (KDA q/k/v/o + gates + β; attention
q/k/v/o), so the MLP is 56 % of matmul MACs against 62 % of matmul time — the gather of the sparse down projection is
more expensive per MAC; the measured site split is used.
Not included: the fast-weight head reads the top 32 codes of layers 12–15 (independent of d_mlp after the scan);
memory/cache effects of a 25–50 % larger MLP weight arena (the dense up weights stream through L2 for every row).

**Break-even.** With these prices, a width change of Δu units per layer must move the in-sample CE by
|ΔCE*| = (4,980 B + 150 KB/h · 9.28 mh) · |Δu| / (56.65 MB per bit/token) = **1.12·10⁻⁴ bits/token per
unit-per-layer**:
**0.0288 bits/token (2.05 % of 1.405) for ±256 units**, 0.058 for +512. With the measured activity of new units the
growth break-even rises to **0.031** (w1280) and 0.063 (w1536). Without any time charge (weights only) the break-even
is 0.0225 for ±256.

## 4. The proposed full experiment (lead's 4-GPU jobs)

**Arms** (control = the train-a recovery run, already paid for): **w1280** (+256 units, widen) and **p768** (−256 units,
Fisher prune), both from the de-quantized shipped weights with the recovery's own `cfg.json` (60 epochs of upstream's
b1 plan, evaluations at 1, 2, 4, 8, 12, 16, 24, 32, 48, 60). A symmetric ±256 pair gives the marginal rate at the
shipped width by central difference (and the curvature), and both widths are multiples of 64. Optional third arm
**w1536** (+512) if the ±256 pair lands near break-even (same GPU time +3 %, but needs 80 GB nodes, section 2.3).

**Cost** (A100-40GB; bf16 0.48 GPU-h per full epoch at 1024 from bring-up 18344762; width factor from 18346388:
×1.027 at 1280, ×1.056 at 1536, ×0.966 at 768 from the pilots; in-run eval ~0.2 GPU-h):

| arm | training | 10 evals + eval0 | total | wall on 4 GPUs |
|---|---:|---:|---:|---:|
| w1280 (from start) | 60 × 0.48 × 1.027 = 29.6 | 2.2 | **≈ 31.8 GPU-h** + staging | ≈ 8.0 h |
| p768 (from start) | 60 × 0.48 × 0.966 = 27.8 | 2.2 (+ Fisher ~0.1) | **≈ 30.1 GPU-h** + staging | ≈ 7.5 h |
| w1536 (optional) | 60 × 0.48 × 1.056 = 30.4 | 2.3 | ≈ 32.7 GPU-h + staging | ≈ 8.2 h |
| (graft variant g30-*: not recommended, section 2.5) | 30 epochs | 3 evals + eval0 | ≈ 15.6 / 15.0 GPU-h | ≈ 4 h |

Staging (210 GB to node-local disk) is per job; train-a's `stage` line will give it. The two primary arms can run in
one 4-GPU allocation one after the other (~16 h) or as two jobs.

**Resolution.** The in-sample evaluation is deterministic (identical to 16 digits across jobs); what separates arms
is the training run itself. Break-even is |ΔCE| = 0.0288 bits/token for ±256 units, and that is the scale that has to
be resolved: run-to-run noise of a matched fine-tune (GPU nondeterminism only; same data order) is expected to be
O(10⁻⁴) — two orders smaller — so one pair per width decides unless the result lands within ~±0.003 of break-even, in
which case a replicate is needed. The pilots (section 2.4) show arms crossing after ~250 optimizer steps (half a full
epoch) and the gap growing to the end of the plan;
the decision uses the epoch-60 values, the curve tells whether the gap is still opening at the end (exchange.py reports
the ΔCE slope over the last two evaluations).

**Bind** (from the slot-05 worktree, after the recovery run has written `recovery/cfg.json`):
```bash
cd $HP_WORK/wt/05-growth
bash harness/gpu/growth/bind05.sh full05-w1280 growth/arm.sh harness/gpu/growth/arms/full-w1280.env
bash harness/gpu/growth/bind05.sh full05-p768  growth/arm.sh harness/gpu/growth/arms/full-p768.env
sbatch -A $HP_ACCOUNT --gpus=4 -t 12:00:00 -J hp-gpu-05-w1280 --export=ALL,SLOT=full05-w1280 harness/slurm/gpu_slot.sbatch   # 38.5 of 40 GB: OOM-resume risk, -C fat is safer
sbatch -A $HP_ACCOUNT --gpus=4 -t 12:00:00 -J hp-gpu-05-p768  --export=ALL,SLOT=full05-p768  harness/slurm/gpu_slot.sbatch
# analysis:
$HP_PY harness/gpu/growth/exchange.py --control $HP_WORK/runs/l0-train-a \
   --arm $HP_WORK/runs/05-growth/full/w1280 --arm $HP_WORK/runs/05-growth/full/p768
```
An arm that runs out of time stops cleanly at an epoch end (watchdog 40 min before the limit); submitting the same slot
again continues it. `arm.sh` refuses nothing silently: init checks, eval0 and every stage have their own log under
`$HP_WORK/runs/05-growth/<tag>/<arm>/jobs/<job>/`.

## 5. What would falsify the conclusion

* The decision rests on four links; each can be checked: (1) bf16 ΔCE carries over to the int4/QAT model — test: QAT
  finish of the winning arm and the control (slot 04's chain) and compare strict ΔCE; (2) the proxy slope 0.93
  (beehive's matched pair agreed to 2.1 %); (3) new weights cost 3.20 bits — the size term may make them cheaper
  (favours growth) or the QAT may need more precision (favours pruning); measured by exporting the QAT'd arm with the
  NP2 writer; (4) the hour price — measured exactly by slot 02's L1 harness on a build with the changed width (needs
  the engine changes of section 6, cheapest for p768: only the fast-weight msd divisor and `config.ints[5]`).
* A 60-epoch fine-tune under-trains new capacity relative to upstream's ~1,600-epoch history: the growth arm's ΔCE is a
  lower bound (and the prune arm's damage an upper bound). If the ΔCE of w1280 is still opening at epoch 60 by more
  than ~10⁻⁴ bits/token per epoch, extrapolate before concluding "growth does not pay".
* C40 pilot numbers are not full-stream evidence (section 2.4). If the full w1280 arm shows ΔCE below −0.031 the
  pilots' direction holds at the decision scale; if it shows less than a third of the C40 effect, growth does not pay.
* Judgement (not measured): on the full package I expect |ΔCE| for ±256 units well below the C40 values and probably
  below break-even for growth (the shipped model is far from memorising 488 M tokens and upstream saw little gain from
  more bf16 epochs); pruning is then the more likely winner. This is exactly what the two arms test.

## 6. Engine changes a different width needs (read, not implemented)

From `compressor/src/tf1/` of `baseline/cmix-neif-2.0`:
* `opt/arena_build.h:146` `DMLP = 1024`, checked against the container's `config.ints[5]` (`arena_build.cpp:91-94`,
  stop 184); `arena_build.cpp:120` stack buffer `fold[max(DMLP, V)]`; the weight pool is a fixed 16 MB (20 MB with
  side channels, `arena_build.cpp:105`, `take()` unchecked): ~5.2 KB per unit-per-layer of arena ⇒ +256 units needs
  +1.3 MB, which must be checked against the pool.
* `opt/qmat_dense.cpp:467/527/585/592`: `rows_padded > 1024` dies (E197/E199); `float y[1024]`, `y[QGEMM_TILE][1024]`
  (64 KB of stack, 96 KB at 1536). Constants.
* `opt/model_opt.cpp:65` `DMLP = 1024`; `q768[DMLP]`, `idx768[DMLP+16]` (375-376); fast-weight arrays (472-485, 506:
  dW = FWK·DMLP·D·4 B = 3 MB at 1024).
* **Structural:** `opt/model_opt.cpp:1024` `static_assert(DMLP % 2 == 0 && (D/64)*V*2 >= DMLP)`: the fast-weight
  head folds its msd sums into the 3·208·2 = 1,248-step gxn loop, so **d_mlp ≤ 1,248**; 1280 and 1536 need the msd
  loop (1030-1039) restructured. `model_opt.cpp:1053` divides msd by the constant DMLP, not the layer's width (a pruned
  fast-weight layer would average in zeros).
* Narrower layers already load (`arena_build.cpp:225-227` takes the width from the tensor shape; comment at 1-3), so
  pruning needs only the msd divisor fix and the `config.ints[5]` value. Up rows are padded to multiples of 8, the
  nonzero scan has a scalar tail, indices are uint16: no multiple-of-64 requirement in the kernels; but the NP2
  container's Lehmer permutation groups are whole groups of 64 rows (`weights_io_compressed.cpp` ~460) ⇒ keep widths
  multiples of 64 (768, 896, 1280, 1536 are).
* 16-bit accumulation is independent of d_mlp (up: K = 192 always, 12 products per int16 lane; down: flush to int32
  every 18 column pairs, `qmat_sparse.cpp:192-197`).
* Training side: none. `d_mlp` is `overrides.d_mlp` of the chain configs; the export (`export_v3_ar.py`, NP2 writer)
  takes shapes from the tensors (not re-checked for widths ≠ 1024: to verify before a real export).
