# Slot 110: 10 % gates (CPU), five cheap checks from the 10 %-target idea swarm

_2026-12-24. Branch `exp/110-ten-pct-gates` (worktree `$HP_WORK/wt/110`), runs `$HP_WORK/runs/110-gates/`, results
copied to `results/110/`. CPU only, account berzelius-2026-371: 3 jobs, **0.21 core-h** (≈ 0.013 GPU-h eq), no GPU.
Kill lines were pre-registered in `board/slots/110-ten-pct-gates.md` (commit 4bde9b7) before any job. Source: slot 109
(`docs/notes/109-ten-percent-swarm/`, triage.json "deep" entries T008, T039, T036, T106, T041, T103, T092)._

## Answer

| gate | measured | 10 %-scale line | award-scale line | verdict |
|---|---|---|---|---|
| 1. T039/T008 LUT kernels | best exact low-bit kernel vs the shipped int4 MLP path, d_mlp 2770, worst condition: **r_min = 1.28 (2-bit), 1.32 (ternary)**; best condition 1.41; lossy int8-table bound 1.58–1.71 | < 1.5 closes the family | < 1.5: no width at award scale either | **closed** (both) |
| 2. T036/T039/T106 paper certificate | best time-feasible dense cell at measured harshness: **−0.36 MB** (generous corner: β 0.20, no curvature); −0.0 … −0.18 MB at β 0.12 | no cell ≤ −2 MB ⇒ close | no cell ≤ −0.5 MB ⇒ close | **closed** (both) at measured harshness; reopens only if from-scratch harshness is ≤ 0.2–0.35× (10 %) or ≤ 0.46–0.92× (award) of today's |
| 3. T041 step 0 retention | rung/bf16 **gain** → full-scale **post-QAT** gain: wd0 0.17–0.21 (0.32 cooldown-corrected), Quant-Noise −0.97 (sign wrong in S), class B (bf16 → QAT, full scale) median **0.13**; bf16 ladder on losses/capacity in bf16: 0.78–1.42 | median < 0.25 ⇒ cancel T041 | 0.10–0.25 ⇒ widen rung lines by 1/retention | **closed** for 10 % (T041 cancelled); award: usable only with lines widened ≈ 6–8× |
| 4. T103 stage 0 prefix-support bit mass | final-coder bits on non-verbatim rows whose rare word/entity (window df ≤ 2) is in the top-2 earlier neighbours: **0.035 MB in the window ⇒ 0.05–0.12 MB full stream** (pre-registered match criterion: 0.04–0.05 MB) | < 4 MB ⇒ kill retrieval | < 1 MB ⇒ kill | **closed** (both); 10 % line holds up to df ≤ 100 (3.4 MB), award line up to df ≤ ~15 |
| 5. T092 pre-screen | not run: no per-row in-sample / held-out dump exists; producing one needs the GPU trainer (fla/flex kernels) | < 25 % kill, ≥ 40 % oracle | < 20 % kill | **skipped** (input missing; ≈ 0.1 GPU-h job specified below) |

**Implication for the T040 from-scratch low-bit rungs planned for January (25–35 GPU-h): don't run them as planned.**
* Their wide arms (ternary at ≈ 2.3 N, 2-bit at ≈ 1.6 N) are closed by time, whatever the rungs show: with the best
  exact kernel (r ≈ 1.3) a low-bit model can be at most ≈ 1.4× today's parameters inside 53.5 h, and the paper
  certificate gives ≤ −1 MB even at literature-level harshness (gate 2, κ 0.53).
* What is left is the **equal-N bytes question** (2-bit / ternary at today's N, trained from scratch, against int4 + λ).
  That is award-scale at most: it clears −0.5 MB only if from-scratch harshness falls to ≈ 0.46–0.73× today's (κ*,
  β 0.12), and −2 MB only below ≈ 0.2–0.35×.
* A rung measurement of a precision **gain** has transferred to full-scale post-QAT S at ≈ 0.13–0.2 (gate 3, n = 2
  decisive pairs plus class B). A rung "pass" would still need a full-scale confirmation (≈ 30–60 A100-h).
* If the budget has nothing better: one equal-N harshness pair (int4 + λ vs 2-bit vs ternary, from scratch, k40 and k20,
  ≈ 6–10 GPU-h). Kill if κ_scratch > 0.7 at both rungs. Drop every widened arm.

## Gate 1: LUT-kernel microbenchmark (T039/T008)

**Method.** `harness/slot110/bench110.cpp` includes the shipped engine kernels of the slot 80 candidate tree
(`compressor/src/tf1/opt/qmat_dense.cpp`, `qmat_sparse.cpp`, unchanged) and adds the low-bit kernels below. Build:
clang 18 in `hp-build.sif`, `-O3 -march=x86-64-v3 -mtune=znver2 -fno-unroll-loops` (the release flags of the fast
part). Kernels:

* **U0 / D0 (shipped).** `qgemv_i32` on the int8 G8 arena; `qsparse4_i32` on 128-B int4 columns. D0b is the int8-column
  variant, for reference.
* **U2d.** 2-bit packed weights, shift/and decode, codes as the unsigned `vpmaddubsw` operand, exact scalar correction.
* **U2L.** LUT over weight pairs: 4-bit index into a 16 × int16 table, exact via lo/hi `vpshufb`.
* **UBSt / UBS2.** Bit-sliced, 4-input subset-sum tables. Ternary uses pos/neg planes; 2-bit is bit-serial (T-MAC
  style, T and 2T).
* **U2Lq.** Lossy bound: int8 tables (T-MAC fast path). It changes the network's function, so it is not a candidate.
* **D2d.** 2-bit packed 64-B columns (one cache line), the shipped column-pair gather.

Tables are built inside each timed call. **Every kernel's int32 outputs equal a scalar reference** on all 16 layers ×
8 tokens: 2.2 M outputs at d_mlp 2770 and 0.86 M at 1024, 0 mismatches. U2Lq is checked against a scalar emulation of
its own integer arithmetic (relative RMS error vs the exact dot 1.6 %).

**Setup.**
* Shapes: up 2770×192 (dense input), down 192×2770 at 14 % nonzero inputs (388 active columns). d_mlp 1024 is run as
  calibration.
* 16 layers with distinct random weights; one token at a time, layers in sequence; up then down per layer, as in situ.
* Shipped arenas: 14.6 MB. Low-bit arenas: 5.0 MB.
* Conditions: clean; 1 MiB/token cache pollution; pollution plus an L3 co-tenant (read-modify-write sweep over 64 MiB
  on core 26, same 32 MiB L3 as the bench core 25, not its SMT sibling).
* 21 rounds × 384 tokens; configurations interleaved and rotated per round; ratio per round, median reported.
* Job 18859291, node228, AMD EPYC 9534 (Zen 4).

**Results, d_mlp 2770** (ratio = shipped time / candidate time at equal shape = weights per second; > 1 is faster):

| condition | shipped up / down (TSC cyc per layer) | 2-bit best (P2d) up / down / pair | ternary best (PBSt) up / down / pair | lossy bound pair |
|---|---|---|---|---|
| clean | 17,900 / 4,958 | 1.29 / 1.28 / **1.28** | 1.29 / 1.42 / **1.32** | 1.62 |
| pollution 1 MiB/token | 18,786 / 6,877 | 1.34 / 1.40 / 1.35 | 1.35 / 1.61 / 1.41 | 1.71 |
| pollution + L3 co-tenant | 19,760 / 17,398 | 1.41 / 1.32 / 1.37 | 1.42 / 1.33 / 1.38 | 1.58 |

At d_mlp 1024 the ratios are the same within 0.05: r_min is 1.27 for both 2-bit and ternary, and the lossy bound is
1.50. Per-round ranges are ±0.02–0.1. The full table, with up and down separately for all six candidates, is in
`results/110/kern/summary.txt`.

**Verdict: r_min = 1.28 (2-bit) / 1.32 (ternary) < 1.5 ⇒ closed at both scales.** Even the lossy int8-table bound,
which would need the network trained to that arithmetic, stays in the 1.5–1.8 "bytes-only" band.

**Why.**
* The shipped up kernel is compute-bound, not memory-bound. An L3 co-tenant slows it by only 10 %, at 27–30 weights per
  TSC cycle.
* The shipped kernel does ≈ 13 weights per vector ALU op (one `vpmaddubsw` + one add per 32 weights). An exact LUT needs
  two `vpshufb`, two unpacks and two adds per lookup, i.e. ≈ 8.5–10 weights per op. Decoding 2-bit codes costs
  shift + and per 32 weights.
* The 1.3× comes from the 3× smaller arenas, not from cheaper arithmetic.
* The sparse down projection gains ≈ 1.3–1.6× from one cache line per column instead of two. The co-tenant hurts the
  shipped gather 3.5× (4,958 → 17,398 cycles), but the 2-bit columns only 1.32× less.
* Published T-MAC / bitnet.cpp gains come from memory-bound, multi-threaded, large-matrix GEMV with lossy int8 tables.
  None of those conditions holds here.

Caveats:
* Measured on Zen 4 (EPYC 9534) with AVX2 only, as the release build; not re-measured on the judge's core type
  (Zen 2/3 throughput for `vpshufb` / `vpmaddubsw` differs by tens of %, but both kernel families use the same
  instructions, so the ratio's size is set by the op counts below). AVX-512 VBMI/VNNI is outside the build.
* Weights are random, so timing does not depend on their values. Activity is Bernoulli at 14 %, not today's clustered
  pattern.
* Attention/KDA and the epilogues are not included. They would not change the ratio's sign.

## Gate 2: paper certificate (T036/T039/T106)

**Method.** `harness/slot110/cert110.py` (standard library, seconds) computes

ΔS(m, b, β, pt, κ, copies, r) = copies·(m·N0·b/8 − C0) + K(pt)·[−β ln m + κ·P(ln(b0/b))]

with these inputs:
* N0 = 9.29 M, C0 = 3,483,102 B (p2l2x20), b0 = 3.00 bits/weight.
* K = pt × 60.9 MB per bit/token.
* **P(x) = 0.136 x + 0.233 x²**: the low-bit CE penalty at fixed N, least-squares fit to the full-scale QAT arms:
  l1/l3x20 vs l2x20, p2l15x/p2l26x vs p2l2x20, s51q3 (±3 grid, +0.066 at R 1.365), s51t1 (ternary, +0.604 at R 3.84,
  epoch 1). Without the ternary point the fit is 0.127 x + 0.275 x².
* The fitted penalty is 0.093 bits/token at 2.0 bits/weight, 0.18 at 1.6, 0.28 at 1.3 and 0.43 at 1.0.
* κ scales the penalty for harshness: 1 = as measured on warm starts (h ≈ 1.9); 0.53 = literature level (h 1);
  0.25; 0 = free bits.
* Hours = 52.1 − 15.3 + 15.3·m/r(b). Only the matmuls scale; all other time is held fixed, which favours the wide
  model. A cell fits if it is ≤ 53.5 h. r = 1 for b ≥ 2.5; for low-bit b, r = 1.28 (gate 1, exact), 1.58 (lossy
  bound) or 2.5 (hypothetical).
* A buyback variant pays hours above 52.1 at 77 KB/h, up to 10 h over the rule.
* Coarse grid in `results/110/cert110_grid.tsv` (8,064 cells); fine grid for the κ thresholds (m 1–4 by 0.05,
  b 0.8–3.0 by 0.05).

**Results** (copies 2; best time-feasible cell; negative = S smaller):

| r scenario | pt | β | best ΔS at κ 1 | at κ 0.53 | κ* for −0.5 MB | κ* for −2 MB | capacity increment (m > 1 over m = 1) at κ 0.53 / 0.25 |
|---|---|---|---|---|---|---|---|
| measured exact (1.28) | 0.51 | 0.12 | −0.18 | −0.80 | 0.69 | 0.24 | 0.00 / −0.01 |
| measured exact | 0.51 | 0.20 | −0.18 | −1.05 | 0.73 | 0.33 | −0.25 / −0.73 |
| measured exact | 0.765 | 0.12 | −0.01 | −0.36 | 0.46 | 0.20 | 0.00 / −0.29 |
| measured exact | 0.765 | 0.20 | −0.36 | −1.27 | 0.92 | 0.35 | −0.91 / −1.41 |
| lossy bound (1.58) | 0.765 | 0.20 | −0.52 | −1.71 | 1.01 | 0.47 | −1.35 / −2.33 |
| hypothetical 2.5× | 0.765 | 0.20 | −0.52 | −1.91 | 1.01 | 0.52 | −1.54 / −3.74 |

* At measured harshness (κ 1), no time-feasible cell clears even −0.5 MB with a real kernel. The best is −0.36 MB, at
  the generous corner: β 0.20, no curvature, free spare hours.
  * At pt 0.51 the −0.18 MB is the λ frontier itself (b 2.5, m 1): a pass-through artefact, not a low-bit result.
* **10 %-scale: closed.** No feasible cell reaches −2 MB unless κ ≤ 0.20–0.35 (exact kernel), i.e. unless a
  from-scratch low-bit model loses ≤ ⅓ of what warm-started QAT loses. Even with a hypothetical 2.5× kernel κ must be
  ≤ 0.52.
* **Award-scale: closed at measured harshness.** −0.5 MB needs κ ≤ 0.46–0.92. At κ 0.53 most of the gain is the
  **equal-N bytes route** (m = 1, b ≈ 2.0–2.5). The width increment is 0–0.9 MB, because time caps m at ≈ 1.25–1.4.
* **Copies = 1 sensitivity** (weights paid once; the rules forbid it, T013).
  * Grid, κ 1: 0 MB strict with the measured kernel (time binds), up to −1.45 MB with buyback; −1.86 MB with a
    hypothetical 2.5× kernel. At κ 0.53: −0.43 MB (measured kernel), −3.9 MB (2.5× kernel).
  * Slot 28's `frontier.py` rerun at copies 1 (int4 width, d ≤ 1440 for run time; `results/110/frontier28-copies1/`):
    Monte Carlo p50 ΔS* = −321 KB, p5 = −2.0 MB, P(award by resizing) = 0.27. At copies 2 the same run gives p50
    −42 KB and P = 0.
  * So even if weights counted once, the 54 h budget keeps dense capacity below 2 MB at p95.

## Gate 3: retention table (T041 step 0)

Paper only. The table was compiled from the slot notes (33, 38, 44, 46, 66, 68, 72, 73, 80, 91 and others) by a
read-only research agent and spot-checked here. Retention = realised / predicted, same units.

**Class A: ladder (rungs 267 k–966 k params) → full scale.**

| case | predicted | realised at full scale | retention |
|---|---|---|---|
| C1 w1536 widen (33) | −0.0217 b/t | −0.0205 bf16 | 0.94 |
| C2 p768 / C3 p512 (33) | +0.0274 / +0.0560 | +0.0386 / +0.0712 | 1.41 / 1.27 (losses) |
| C4 win1024 / C5 tie (33) | +0.0103 / +0.0911 | +0.0080 / +0.0827 | 0.78 / 0.91 |
| P3 depth prune (38) | +0.0252 | +0.0359 | 1.42 (loss) |
| **wd0** (44 → 80) | −0.0152 b/t, i.e. −0.71 MB (bf16 ladder) | −0.00254 b/t, −146 KB (20-ep QAT) | **0.17 (b/t), 0.21 (S)**; 0.32 after slot 106's cooldown correction |
| **Quant-Noise** (73 → 80) | ΔS −70 KB (rung QAT) | +68 KB (container +76 KB) | **−0.97 (sign wrong in S)**; CE alone ≈ 1.2 |

**Class B: bf16 gain → post-QAT gain, full scale.**

| case | retention |
|---|---|
| parent2 vs recovery parent (04/68) | 0.20 |
| ±15 all groups, PTQ → QAT (45) | 0.125 |
| mixed precision, arms A / B (46) | 0.13 / 0.096 |
| cooldown gain inside QAT (91) | 0.84 |

Class B median: **0.13**.

**Class C (other proxies):** 37 pairs in all. Examples: S predictions of full compress runs 0.83–1.09; kNN proxy vs
the real coder 0.15 (14); K-FAC estimates 0.03 (90); from-scratch → inserted conv gains 0.02–0.09 (32).

**Reading.**
* Medians: class A 0.93, A + B 0.78, all 0.86. These are dominated by bf16 *losses*, which the ladder calibrates well
  (×0.8–1.4).
* The quantity T041 needs is a rung bf16 **gain** carried to full-scale **post-QAT S**. It has two direct pairs (wd0
  0.17–0.32, QN −0.97) plus class B (median 0.13). Over the 8 gain-type rows the median is **0.15**.
* Rank agreement on class A is perfect (Spearman 1.0, 7 pairs) but is driven by large losses. Sign agreement is 8 of
  9; the miss is QN in S.
* No capacity or architecture gain has ever been confirmed post-QAT at full scale. Slot 66's rung QAT retention of
  width gaps (0.8–1.0) is rung-only.
* **Verdict.** 10 %-scale: median retention on the decisive slice ≈ 0.13–0.15 < 0.25 ⇒ **the architecture-search
  route (T041) is cancelled.** Award-scale: 0.10–0.25 ⇒ rung screens of training-state, precision or "learns
  faster" gains are usable only with kill lines widened ≈ 1/0.15 ≈ 6–8×, and any pass needs one full-scale QAT
  confirmation.
* The evidence is thin: n = 2 direct pairs, one confounded (QN rode on wd0), one seed each.

## Gate 4: T103 stage 0, prefix-support bit mass

**Method.** `harness/slot110/t103.py`, jobs 18859339 and 18859359 (≈ 80 s, 10 GB RSS).

* **Input.** Slot 43's per-stream-byte final-coder dump (`runs/43-replay/dump/l1_dump.bin`, p2l2x20 container),
  article zone 18.93 M → 99.2 M stream bytes: 80.3 M bytes, 14.35 MB coded, 21,738 complete pages. Slot 09's dump
  (to 49.6 MB) is a prefix of the same zone with an older container and was not needed.
* **Rows.** Word tokens of the transformed stream: runs of [a-z0-9] and dictionary-code bytes, with '@' capital flags
  (21.6 M occurrences, 842 k keys). Link targets are rows too.
* **Retrieval.** Strictly causal inverted index over earlier pages. The query is the page's own rare keys (df ≤ 50,
  idf-weighted). It uses the whole page, an oracle-side upper bound. The top-2 earlier pages are kept; 99.7 % of pages
  get a neighbour.
* **Tag.** A row is tagged if its key's window df ≤ T, the key occurs in the top-2 neighbours, and the row is not
  verbatim.
* **Verbatim criterion.** Pre-registered: the match length field ≥ 8 at the row's first byte. That field turned out
  to be the length of the current context match whether or not it predicts the byte: 60 % of bytes have it, and they
  carry 60 % of the bits. So the main reading uses a refined criterion: every byte of the row predicted right by the
  match channel at length ≥ 8. This tags more rows, which is conservative for a kill. Both are reported.
* **Threshold.** df < 1e-5 of ≈ 116–243 k pages is ≤ 1–2 documents. The window df ≤ 2 filter is a superset of that,
  so the mass is an upper bound.
* **Extrapolation.** To the 76.4 MB article zone (plus the other zones at the window share), flat and log-growth in
  page index. `harness/slot110/ex103.py`, `results/110/t103/extrap.txt`.

**Results** (MB of final coder output = bytes of S; full stream = flat / log-growth):

| window df ≤ | top-2 support, refined | full stream | top-2, pre-registered criterion | full | first occurrence only | full | any earlier page (ceiling of a causal store) | full |
|---|---|---|---|---|---|---|---|---|
| **2 (pre-registered)** | 0.035 | **0.12 / 0.05** | 0.009 | 0.05 / 0.04 | 0.031 | 0.11 / 0.05 | 0.155 | 0.91 / 0.88 |
| 5 | 0.107 | 0.41 / 0.23 | 0.032 | 0.17 / 0.17 | 0.088 | 0.34 / 0.17 | 0.480 | 2.68 / 2.98 |
| 10 | 0.184 | 0.76 / 0.62 | 0.055 | 0.30 / 0.31 | 0.144 | 0.60 / 0.42 | 0.811 | 4.39 / 5.15 |
| 30 | 0.358 | 1.73 / 1.67 | 0.104 | 0.63 / 0.65 | 0.256 | 1.22 / 1.06 | 1.49 | 7.95 / 9.51 |
| 100 | 0.629 | 3.37 / 3.47 | 0.164 | 1.02 / 1.06 | 0.411 | 2.12 / 2.03 | 2.54 | 13.6 / 16.0 |
| 1000 (common words) | 1.73 | 11.8 / 11.4 | 0.330 | 2.20 / 2.15 | 1.04 | 6.43 / 6.19 | 5.69 | 33 / 36 |

**Verdict: 0.05–0.12 MB at the pre-registered rarity < 1 MB < 4 MB ⇒ retrieval closed at both scales.**
* This is the total final-coder mass on supported rows, before any recovery fraction (≤ 50 % assumed by the swarm),
  and before netting what SEMCACHE and PPMd already take.
* The 10 %-scale line still holds with the rarity filter loosened 50× (df ≤ 100: 3.4 MB). The award line holds to
  df ≤ ~15.
* Above that the "support" is ordinary vocabulary, which is not what retrieval of memorised facts would recover.
* Even the ceiling (support anywhere earlier, df ≤ 2) is 0.9 MB.
* The support share does not grow with page index within the window (top-2, df ≤ 2: decile shares 0.9 % in the
  first decile, then 0.1–0.3 %), so the extrapolation is not hiding a late surge.

## Gate 5: T092 pre-screen (skipped)

* The pre-screen needs per-row bits of an in-sample and a held-out rung model on the same kind of documents, with
  link positions. Slot 67's evaluation (`harness/explore67/heldout67.py` on exp/67-priced-objective, GPU job 18481798)
  kept only per-bin sums (`runs/67/res-{ins,held}.json`, binned by PPMd prior). No per-row dump exists.
* Producing one needs the rung models' forward pass. That is the GPU trainer stack (fla KDA, flex attention, NCCL init),
  outside this slot's CPU-only cap, and a CPU port would be the scope expansion the brief rules out.
* **Ready-to-run spec for the lead (≈ 0.1 GPU-h).**
  * Patch `heldout67.py` to also write, per scored row, (document id, position, target token, tf nats) for k40_c128 on
    `pkg/s33-k40` (in-sample) and `pkg/s67-k40p1` (held out).
  * On CPU: tag rows within 32 tokens after a resolved `[[link]]` mention in the package tokens.
  * Share = Σ_tagged(held − in, PPMd-difficulty-controlled as in slot 67) / Σ_all.
  * Lines as pre-registered: < 25 % kill (10 %), < 20 % kill (award), ≥ 40 % to run the oracle.
* Expectation from gate 4 and slot 67: the advantage sits on rows the CPU side finds hard, mostly novel words (74 % on
  PPMd p < 0.1), so a ≥ 40 % concentration after links is unlikely. T092 was already refuted by the red team
  (0.05 MB, p 0.02).

## Compute
| job | what | cores × wall | core-h |
|---|---|---|---|
| 18859291 | gate 1 kernels (6 runs, 2 shapes × 3 conditions) | 4 × 1:50 | 0.12 |
| 18859339 | gate 4 tagger, pre-registered criterion | 2 × 1:12 | 0.04 |
| 18859359 | gate 4 tagger, refined criterion (both reported) | 2 × 1:21 | 0.05 |
| total | | | **0.21 core-h ≈ 0.013 GPU-h eq** |

Login node: compiling, an 8-token exactness check and a 16-token smoke run of the bench, a 2 MB-slice test of the
tagger, the paper scripts. Each took a few seconds.
