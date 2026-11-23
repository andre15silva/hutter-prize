# Slot 29 (fresh explorer): reduced-precision CM learners (dead on paper), then a conditional MLP up projection

Branch `exp/29-cond-up` (worktree `$HP_WORK/wt/29`, code in `harness/explore29/`, engine hooks under `-DHP29` in
`compressor/src/tf1/opt/model_opt.cpp`). Evidence in `$HP_WORK/runs/29/`. CPU used: about 12 core-hours.

## Families written down before reading the main line (ceilings were guesses then)
1. Integer / low-precision transformer kernels: 1.1-2.0 MB of hours. **Slot 08's family.**
2. SMT: the second hardware thread of the one core: 0.5-1.5 MB of hours. **Dead by the judging rules** (below).
3. Single-thread software pipelining of CM cache misses under transformer matmuls: 0.3-0.7 MB. Close to slot 15
   (prefetching gave nothing measurable).
4. MoE / conditional width of the MLP at fixed parameter bytes: 0.4-0.9 MB of hours. **Done here as a conditional up
   projection (same weights, no retraining).**
5. Recurrent / state-space layers instead of softmax attention: dead by fact (12 of 16 layers are already KDA).
6. Compressor-derived (ship-once) tables: slot 12.
7. **Reduced-precision arithmetic in the CM's online learners: claimed first** (dead on paper, below).

## 1. Reduced-precision CM online learners — dead without compute
Pre-registered kill line: float learner kernels < 15 % of run time (< ~7 h) => ceiling < 0.3 MB.
From slot 02's profile (job 18344740) and the source: fxcm's own mixers are already int16 AVX2 (`models/fxcmv1.cpp`
Mixer1, `_mm256_madd_epi16`); BITLSTM (0.9 h) has frozen bf16 weights and no backward pass; the float online learners
are the layer-0 mixer bank (2.2 h) and the final mixer + SSE (0.25 h); with the fast-weight head (3.0 h, a memory-bound
gather) everything float and learning is 6.35 h = 12.9 %. Halving it frees ≤ 3 h, ≤ 0.25 MB even at 83 KB/h, and freed
hours are not credited.

SMT is dead by the judging mechanics, not by a measurement: the Judging Assistant times wall clock in a `--cpus 1`
Docker container (docs/community.md B.1), which is a CFS quota, not a pin, so a second hardware thread draws the same
quota. The decoder's transformer -> CM chain is serial per token as well.

## 2. Conditional MLP up projection (time family)
**Idea.** The MLP up projection is a dense int8×int4 GEMV over 1,024 units (6.9 h of the 49.2 h, slot 05's split of
slot 02's profile), but after relu² and int8 quantisation only 5-18 % of the units are non-zero (mean 12.4 % here).
Compute only the units that can be non-zero. Variants: (a) exact, bit-identical bounds; (b) a cheap predictor whose
kept units are computed exactly and the rest forced to zero (approximate, deterministic, so both programs agree).

**Not assumed:** that exact bounds are useless; that a cheap predictor exists; that the lost small codes cost no bits.

**Data.** `row29 dump` (engine hook) on a fixture of 200 documents drawn over the whole full package (seed 29,
cap 8,192 rows, 1,049,554 rows, 980,293 scored; job 18423234): MLP-up input codes and output codes of every 40th row in
all 16 layers (26,046 rows per layer) and the 16 up arenas. `analyse.py` decodes the arenas (qmat.h G8 format) and
reproduces every dumped relu² code exactly (all 16 layers `reproduce True`). Baseline on the fixture:
1.462333 bits/token (transformer alone, deployed numerics).

### Attempt (a): exact, bit-identical bounds — dead
Progressive evaluation over 6 chunks of 32 input dims (dims permuted by mean |activation|, a free relayout), a unit
dropped once `partial + min(Cauchy-Schwarz, L1·max|w|)` bound of the remaining chunks falls under its exact activation
threshold. The bound never killed an active unit (checked), but **96.9 % of the dense MACs are still needed** (per layer
92.7-98.2 %). Integer activations are too large relative to the threshold for any worst-case bound to bite.

### Attempt (b): covariance-whitened low-rank predictor — dead
Rank r = 8/16/32 factorisation of the sign-folded W under the activation second moment (fit on the first half of the
rows, scored on the second). Keeping 40 % of the units recovers only 71-86 % of the active units (r = 16-32): the
pre-activations are not low-rank-predictable.

### Attempt (c): partial-dims predictor — measured bits; time ceiling too small
Exact partial dot over the m largest-|activation| input dims of each row (a column gather costing m/192 of the dense
MACs), z = (partial + mean residual − threshold) / residual std per unit (fit on the first half of the dump); kept
units get their exact code, the rest are forced to 0 (deterministic, so both programs agree). Engine replay of all 16
layers on the whole fixture (`row29 pd`, job 18423256; `runs/29/pol_18423256/bits.txt`). dS = −Δbits × 47 MB per
bit/token (0.01 bits/token = 0.47 MB). MAC fraction = m/192 + kept (kept units need their full 192-dim dot because the
top-m dims differ per row); "ideal h" = (1 − MAC fraction) × 6.9 h, i.e. assuming the gathered kernels run at the dense
kernel's MACs per cycle.

| policy | kept units | active units lost | Δ bits/token | dS | MAC fraction | ideal h freed |
|---|---:|---:|---:|---:|---:|---:|
| m=64, top 20 % | 0.200 | 17.9 % | +0.01747 | −821 KB | 0.534 | 3.2 |
| m=64, top 30 % | 0.300 | 6.7 % | +0.00433 | −204 KB | 0.633 | 2.5 |
| m=64, top 40 % | 0.400 | 2.3 % | +0.00118 | −55 KB | 0.734 | 1.8 |
| m=64, z ≥ −1.5 | 0.311 | 3.7 % | +0.00164 | −77 KB | 0.645 | 2.4 |
| m=64, z ≥ −2.0 | 0.404 | 1.2 % | +0.00047 | −22 KB | 0.737 | 1.8 |
| m=64, z ≥ −2.5 | 0.504 | 0.29 % | +0.00009 | −4 KB | 0.837 | 1.1 |
| m=96, top 20 % | 0.200 | 8.6 % | +0.00314 | −147 KB | 0.700 | 2.1 |
| m=96, top 30 % | 0.300 | 1.5 % | +0.00036 | −17 KB | 0.800 | 1.4 |
| m=96, top 40 % | 0.400 | 0.19 % | +0.00016 | −8 KB | 0.900 | 0.7 |
| m=96, z ≥ −1.5 | 0.230 | 1.9 % | +0.00033 | −16 KB | 0.730 | 1.9 |
| m=96, z ≥ −2.0 | 0.278 | 0.62 % | +0.00011 | −5 KB | 0.778 | 1.5 |
| m=96, z ≥ −2.5 | 0.331 | 0.16 % | +0.00007 | −3 KB | 0.831 | 1.2 |

Reading: the lost units are the small codes, so bits are cheap (m=96, z ≥ −2.0: 1.5 h of MACs for ~5 KB). But the
MAC count is the whole ceiling, and it is ≤ 1.5-1.8 h at a bit cost under 25 KB. The dense G8 kernel runs at
20-21 MAC/cycle (qmat.h) because it shares every activation load across 8 rows and streams the arena sequentially;
a per-row top-m column gather plus a gather of ~300-400 scattered unit rows with horizontal reductions cannot be
expected to reach that (cost model, **not timed: weak**), and a ~25 % MAC saving at ~0.75-0.8 of dense efficiency
is zero. **Family closed under the plateau rule** (three attempts; (c) improved the estimate only to a ceiling that
is time-only, ≤ 1.8 h, and not credited).

## What it would take / what next
* Shipping (c) would need: a column-major u8 (w+7) copy of every up arena (+3.1 MB RAM, nothing shipped: the loader
  builds it), a pair-interleaving maddubs column kernel, a G8-style gathered-row kernel, and integer per-unit
  thresholds (z0·σ − μ + T folded into one int32). The first check is a microbenchmark of those two kernels against
  `qgemv_relu2q` on the dumped rows (`runs/29/dump_18423234/{arena,mlp}.bin`); if their sum is not under ~0.7 of the
  dense kernel's cycles, nothing is freed.
* Freed hours have no buyer today (slot 21/22/25 lines), so even 1.5 h is worth 0 on the chart.
* My other families are time families too (SMT: rules; software pipelining: slot 15 found the stalls are on addresses
  known only one bit ahead; MoE at fixed bytes: time only, and must lose < 0.0018 bits/token per freed hour). With no
  buyer for hours they are all worth ~0. The useful open question for every time family is the buyer, not the saving.
