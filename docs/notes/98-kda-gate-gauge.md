# Slot 98 — KDA gate bottleneck: GL(64) gauge fix and rank cut (I08) — both closed on CPU

_Status 2026-12-22. Code: branch `exp/98-kda-gate-gauge` (worktree `$HP_WORK/wt/98`), `harness/slot98/`. Runs:
`$HP_WORK/runs/98-gate/{main,front}` (logs in `runs/98-gate/logs/`). Parent: slot 80's `b80w_fin` (latent
`runs/80-bundle/b80w_fin/train/milestones/e0001/model.tch`, NP2 3,469,278 B). No GPU used; CPU ≈ 7.3 core-h.
ΔS = 2·ΔC + s·ΔCE·487,298,491/8 with s = 0.734 (and 0.5)._

## Answer
* **The symmetry is real.** Trainer, quantiser and engine have nothing between `up` and `down` except the int8
  quantiser of the 64-d bottleneck, whose scale is **static** (one learned LSQ scale per gate, `down.quantize_activation.scale`).
  Float gauge transforms with a re-fitted static scale change the loss by +0.0005 ± 0.0002 (pivot-up), −0.00004 ± 0.0002
  (pivot-down) and +0.00006 ± 0.0002 (whitened orthonormal) bits/token: exact in float, ≈ exact with the int8 bottleneck.
* **But fixing it does not save bytes.** The shipped gates are at a QAT optimum *in their own gauge*: 25.5 % zeros,
  2.95 bits per weight. Any GL(64) change of basis turns them into dense generic numbers. Re-rounded onto the same grid
  at the finest sensible precision (per-row MSE-optimal step), the 8–17 % fewer stored weights cost 3.1–3.6 bits each,
  and NP2's shared int4 trees then pay again in the other tensors. Exact NP2 bytes per copy, vs today:
  pivot-up **+63.1 KB**, pivot-down **+59.7 KB**, orthonormal-triangular **+38.0 KB** (with the 0.5 KB pivot lists). Even
  with gate-only coder trees (gates coded alone) the best is −9.2 KB (orthonormal). And each of these points already
  costs +0.012 to +0.028 bits/token (≈ 0.5–1.3 MB of S) of re-rounding damage.
* **CPU kill line (gauge): triggered.** Pre-registered: saving < 15 KB per copy before any re-rounding loss ⇒ closed.
  Measured: no gauge saves anything at matched precision (all ≥ +38 KB in the real container; best −9.2 KB even in the
  idealised gate-only accounting). Only by quantising 1.5–2× coarser do the gauges save bytes, and there the CE damage
  is far larger than what the same coarsening does to today's gates (§4).
* **Rank arm: does not qualify.** Float (unquantised) truncation damage on 152 k held-out tokens: rank 48 +0.0071, rank
  32 **+0.0284 ± 0.0009**, rank 16 +0.109 bits/token. Rank 32 is 6× its break-even (0.0046) and 2× the pre-registered
  3× line (0.0138) ⇒ no GPU. The input-whitened SVD puts 96–98 % of the energy in the top 32 directions, but the last
  2–4 % matter (the gates feed exp/softplus decay and a sigmoid inside the KDA recurrence).
* **No GPU job.** Both arms failed their CPU lines, so the gate-only QAT finish was not run (0 of the 8 GPU-h cap).

## 1. The symmetry in code
* Trainer (`$HP_WORK/train/tree/pysrc/model.py` l.348–375, identical to upstream fx2-cmix-T): `LowRankCastedLinear.forward`
  is `x = self.up(x); x = self.down(x)`. Each `CastedLinear` fake-quantises its *input* with its own
  `quantize_activation` and its weight per row. KDA layers use it for `forget_gate_projection` and
  `output_gate_projection` (d_model 192 → rank `kimi_linear_d_head` 64 → 192), 12 KDA layers ⇒ 24 gates. The forget
  gate output goes to `chunk_kda` as `g` (+ dt_bias, softplus, ×−exp(A_log)); the output gate to `FusedRMSNormGated`
  (sigmoid). Nothing else reads the factors.
* Quantiser (`tft/config.py` `make_quantizations`, `pysrc/quantization.py`): activations `buckets=256`, `block_size=None`
  ⇒ block = the whole 64-vector, **one static learned scale per gate** (LSQ gradient, `scaled_mean` init); round to
  [−128, 127]. Weights: per-row scale, per-row range |q| ≤ 7 (`mixed_q7.npz`, `rx3a.install_mixed`).
* Engine (`compressor/src/tf1/opt/model_opt.cpp` `kimi_layer`, l.598–627): `mm_quant_bias(L.fg_up.m, x_q, L.fg_down.s_act,
  q64b)` — the up matmul's epilogue requantises the bottleneck to biased u8 with the *down* site's static scale — then
  `mm_f32(L.fg_down.m, q64b, graw)`. Same for the output gate.
* So (U, D) → (A U, D A⁻¹) is exact in float; with the int8 bottleneck it needs a new static scale (I refit it so the
  99.9th percentile of |h| keeps its place). Slot 35's census (V/O and the residual only) indeed missed it.
* Note: the CPU strict model is chaotic to fp-level changes (int8 activation rounding flips cascade): float-equivalent
  weights move the first batch (843 tokens) by ±0.004 bits/token; over 152 k tokens the paired se is 0.0002.

## 2. Method (`harness/slot98/`)
* `stats98.py --phase prep` (CPU reference kernels of slot 31's `cpu31.py`): gate input covariance C_x (the int8
  input, 192×192) and 32 k bottleneck samples per gate on 64.5 k scored tokens (shards 0,1 of the seed-31 document
  order); input-whitened SVD of W = D·U; every variant.
* Gauges (`g98lib.py`, P = 64 pivots from column-pivoted QR):
  * `upiv`: U' = U[:,P]⁻¹U (identity block, 64 columns not stored), D' = D·U[:,P]. Stores 64×128 + 192×64.
  * `dpiv`: U' = D[P,:]·U, D' = D·D[P,:]⁻¹ (identity rows, not stored). Stores 64×192 + 128×64.
  * `orth`: LQ, U' with orthonormal rows and its pivot block upper triangular (2,016 zeros not stored), D' = D·L·Q3.
  * `orthw`: the same in the input-whitened metric (decorrelated bottleneck).
* Requantisation on the shipped grid: per row, step = c × the MSE-optimal step of the 15-level quantiser, bf16 scale,
  |q| ≤ 7; collapsed rows stay zero. `ctl` = today's gates through the same rule (c = 1 reproduces today's codes exactly,
  so c > 1 is a pure coarsening of today's lattice).
* Bytes (`bytes98.py`): the shipped NP2 writer (`np2w.py` of the b80w_fin export, options `k fw np2 dead`) on the
  b80w_fin v5 container with the 48 gate matrices replaced; stored shapes as listed (orth: a 1×2080 triangle tensor
  after each up matrix); unit-order groups kept (the 128-row down tensors of dpiv leave the KDA-dim groups, capacity
  unchanged). Base reproduces 3,469,278 B exactly. Each gauge pays an ordered pivot list per gate, log2(192!/128!) bits,
  of which log2 64! come back through the gate's bits-back group: +21.5 B per gate, +0.5 KB per copy (included below).
* CE (`stats98.py --phase eval`): paired forward-only loss on shards 10–13 (152,169 scored tokens, 43 batches), the 48
  gate matrices set explicitly (weight quantiser bypassed; check: the explicit base reproduces the untouched model to
  0.0 nats), all other layers at their shipped codes.

## 3. SVD energy and rank truncation (job 18816843)
Input-whitened energy of W = D·U in the top k of 64 singular values (mean / min over gates):

| k | forget gates | output gates |
|---:|---|---|
| 16 | 0.951 / 0.873 | 0.905 / 0.829 |
| 32 | 0.980 / 0.947 | 0.961 / 0.931 |
| 48 | 0.994 / 0.983 | 0.988 / 0.977 |

Float truncation (whitened-optimal rank-r factors, weights unquantised, bottleneck quantiser off in arm and control;
the control `noact` vs base: +0.00003 ± 0.00025):

| arm | removed weights | ΔCE vs noact (se) | break-even ΔCE | damage / break-even |
|---|---:|---:|---:|---:|
| rank 48, all 24 gates | 147,456 | +0.00703 (0.00047) | 0.0023 | 3.1× |
| rank 32, all 24 gates | 294,912 | **+0.02842 (0.00089)** | 0.0046 | 6.2× |
| rank 32, forget gates only | 147,456 | +0.00641 (0.00042) | 0.0023 | 2.8× |
| rank 32, output gates only | 147,456 | +0.02070 (0.00077) | 0.0023 | 9.0× |
| rank 16, all 24 gates | 442,368 | +0.10854 (0.00300) | 0.0068 | 16× |

Damage per removed weight is 4.3·10⁻⁸ (forget gates at rank 32) to 2.5·10⁻⁷ (rank 16) bits/token, 3–16× the
1.5·10⁻⁸ break-even, before any re-rounding of the
truncated factors. Output gates are far more sensitive than forget gates. The forget-only rank-32 arm (2.8× its own
break-even) was not pre-registered and would also need a QAT finish to recover ≥ 65 % of the damage plus the
re-rounding loss; I note it, I did not run it.

## 4. Gauge bytes and CE (jobs 18816843, 18816932, 18816975; bytes per copy vs b80w_fin)
| family | c | rel. output error | ΔC per copy | ΔCE bits/token (se) | ΔS s 0.734 | ΔS s 0.5 |
|---|---:|---:|---:|---:|---:|---:|
| ctl | 1 | 0.000 | +0.0 KB | +0.0000 (0.0000) | +0 KB | +0 KB |
| ctl | 1.1 | 0.008 | +6.8 KB | – | – | – |
| ctl | 1.2 | 0.009 | +19.6 KB | +0.0039 (0.0004) | +215 KB | +159 KB |
| ctl | 1.3 | 0.017 | +7.9 KB | – | – | – |
| ctl | 1.45 | 0.015 | +31.6 KB | +0.0075 (0.0004) | +400 KB | +293 KB |
| ctl | 1.6 | 0.029 | +7.1 KB | – | – | – |
| ctl | 1.8 | 0.007 | -2.2 KB | +0.0030 (0.0004) | +130 KB | +87 KB |
| ctl | 2 | 0.017 | -11.7 KB | +0.0064 (0.0005) | +263 KB | +172 KB |
| ctl | 2.5 | 0.068 | -24.2 KB | +0.0155 (0.0010) | +642 KB | +422 KB |
| ctl | 3 | 0.054 | -57.8 KB | +0.0268 (0.0007) | +1081 KB | +700 KB |
| ctl | 4 | 0.153 | -102.5 KB | +0.1030 (0.0025) | +4402 KB | +2933 KB |
| upiv | 1 | 0.029 | +63.1 KB | +0.0164 (0.0007) | +860 KB | +626 KB |
| upiv | 1.1 | 0.036 | +55.0 KB | – | – | – |
| upiv | 1.2 | 0.042 | +38.6 KB | – | – | – |
| upiv | 1.3 | 0.050 | +20.2 KB | +0.0266 (0.0008) | +1228 KB | +850 KB |
| upiv | 1.45 | 0.060 | -3.9 KB | – | – | – |
| upiv | 1.6 | 0.073 | -21.6 KB | +0.0358 (0.0010) | +1559 KB | +1048 KB |
| upiv | 1.8 | 0.093 | -37.6 KB | – | – | – |
| upiv | 2 | 0.115 | -48.7 KB | +0.0635 (0.0015) | +2741 KB | +1836 KB |
| upiv | 2.5 | 0.185 | -69.8 KB | – | – | – |
| upiv | 3 | 0.265 | -85.4 KB | – | – | – |
| dpiv | 1 | 0.046 | +59.7 KB | +0.0285 (0.0007) | +1393 KB | +987 KB |
| dpiv | 1.1 | 0.055 | +47.3 KB | – | – | – |
| dpiv | 1.2 | 0.065 | +28.4 KB | – | – | – |
| dpiv | 1.3 | 0.078 | +9.6 KB | +0.0449 (0.0013) | +2025 KB | +1386 KB |
| dpiv | 1.45 | 0.095 | -12.4 KB | – | – | – |
| dpiv | 1.6 | 0.117 | -28.6 KB | +0.0769 (0.0028) | +3383 KB | +2286 KB |
| dpiv | 1.8 | 0.148 | -43.3 KB | – | – | – |
| dpiv | 2 | 0.188 | -54.0 KB | +0.1256 (0.0026) | +5507 KB | +3717 KB |
| dpiv | 3 | 0.407 | -89.8 KB | – | – | – |
| orth | 1 | 0.026 | +38.0 KB | +0.0120 (0.0006) | +612 KB | +441 KB |
| orth | 1.1 | 0.025 | +29.3 KB | – | – | – |
| orth | 1.2 | 0.029 | +15.1 KB | – | – | – |
| orth | 1.3 | 0.033 | -0.6 KB | +0.0165 (0.0006) | +738 KB | +503 KB |
| orth | 1.45 | 0.040 | -21.1 KB | – | – | – |
| orth | 1.6 | 0.049 | -37.0 KB | +0.0230 (0.0009) | +954 KB | +626 KB |
| orth | 1.8 | 0.063 | -51.6 KB | – | – | – |
| orth | 2 | 0.079 | -60.8 KB | +0.0401 (0.0013) | +1671 KB | +1099 KB |
| orth | 2.5 | 0.116 | -81.3 KB | – | – | – |
| orth | 3 | 0.158 | -98.8 KB | – | – | – |
| orthw | 1 | 0.083 | -38.3 KB | +0.0687 (0.0017) | +2996 KB | +2016 KB |
| orthw | 1.1 | 0.084 | -47.7 KB | – | – | – |
| orthw | 1.2 | 0.095 | -56.0 KB | – | – | – |
| orthw | 1.3 | 0.109 | -63.6 KB | +0.0898 (0.0024) | +3889 KB | +2609 KB |
| orthw | 1.45 | 0.129 | -73.7 KB | – | – | – |
| orthw | 1.6 | 0.152 | -82.9 KB | +0.1271 (0.0028) | +5517 KB | +3705 KB |
| orthw | 1.8 | 0.181 | -93.1 KB | – | – | – |
| orthw | 2 | 0.209 | -102.4 KB | +0.2037 (0.0047) | +8904 KB | +6000 KB |

Pivot lists (+0.5 KB per copy) are included in ΔC. ΔCE on 152,169 held-out tokens; "–" = bytes only. The CE of each
row is *before* any QAT finish. Main run c 1–2 (job 18816843; orth/orthw bytes from the rerun 18816932), front run
c 1.6–4 (job 18816975; its orthw variants use a C_x collected with another thread count, ≤ 1 % different).

**Matched-CE comparison with today's gates coarsened (`ctl`).** At ΔCE ≈ 0.016 the control saves 24 KB (c 2.5) where
the best gauge saves 0.6 KB (orth c 1.3); at ≈ 0.023 the control (interpolated c 2.5–3) saves ≈ 46 KB, orth c 1.6
37 KB; at ≈ 0.040 control ≈ 65 KB, orth c 2 61 KB. Pivot gauges are worse still. **At every matched CE, coarsening
today's codes beats every gauge**, and at the gauges' finest precision (c = 1) all of them except the whitened one cost
more bytes than today. The whitened orthonormal gauge "saves" 38 KB only because its MSE-optimal steps are coarse
relative to the function (ΔCE +0.069).

**Kill decision (pre-registered: < 15 KB per copy before re-rounding loss ⇒ closed): gauge arm closed.** No gauge saves
bytes at matched precision; the gauge-fixed parametrisation is not cheaper to code than today's even when the coder
penalty is removed (gate tensors coded alone, c = 1: upiv +2.4 KB, dpiv −2.3 KB, orth −9.2 KB, all < 15 KB).

**Why the ceiling (≈ 36 KB per copy = 4,096 × 24 weights × 2.95 bits) is not reached.** Order-0 entropy of the gate
codes: today 2.949 bits/weight with 25.5 % zeros; at c = 1 the gauges have 3.59 (upiv, 13.7 % zeros), 3.55 (dpiv) and
3.11 (orth) bits/weight. The size-trained codes are sparse and peaked in *today's* basis; a change of basis makes them
dense, and that costs about as much as the removed weights saved. NP2 then adds a second penalty (§5).

## 5. Side finding: NP2's shared int4 trees punish a family whose statistics move
The 24 int4 counting trees of NP2 are shared by all int4 tensors in file order. Changing only the gate *codes* (today's
gates coarsened by c, scales unchanged; `diag98.py`, job 18816905):

| change | gate tensors coded alone | full container |
|---|---:|---:|
| ctl c 1.1 | −5.2 KB | +6.8 KB |
| ctl c 1.45 | −11.7 KB | +31.7 KB |
| ctl c 2 | −19.4 KB | −11.7 KB |
| upiv c 1 | +2.4 KB | +63.1 KB |
| orth c 1 | −9.2 KB | +38.0 KB |

A gate family whose symbol statistics differ from the other families costs 8–60 KB more in the full container than
alone, i.e. in the other tensors' coding. Any idea that changes one family's codes post hoc (gauges, PTQ, pruning) should
be scored with the real container, not with entropy of the family. Conversely, per-family trees might already save
bytes on today's container — a coder question for the crumbs bank (I34 line), not tested here.

## 6. Engine change, had it passed
The pivot-down gauge is the cheap one: the loader expands the 128 stored rows into the 192-row arena (zero fold on
the 64 pivot rows) and `kimi_layer` adds `s_act·(q64b[j] − 128)` to `graw[P_j]` after the down matmul (64 adds per gate
per token); the container carries the ordered pivot list (64 bytes per gate before coding). About 20–40 lines of C++,
≈ 0.3–0.5 KB of decoder, run time ≈ 0 (the down matmul could even skip 64 of its 192 rows). Pivot-up needs the add
inside `mm_quant_bias`'s epilogue, before the int8 requantisation. Not built.

## 7. What would reopen it
Only a gauge-fixed parametrisation trained from the start of QAT, so the size term shapes the gauge-fixed factors
(a full 20-epoch arm, ≈ 40 GPU-h). The measurements here make that a poor bet: at matched precision the gauge-fixed
factors cost as much as today's (gates alone: −9 … +2 KB), and the coder penalty for changed statistics would have to be
removed first. Rank cuts of the gates: 3–6× break-even in float; not worth a finish.

## Compute
CPU only, account berzelius-2026-371: jobs 18816798 (debug), 18816831 (fp check), 18816843 (main screen: stats, 41
NP2 encodes, 23 CE variants), 18816905 (coder split), 18816932 (orth bytes rerun after a layout bug: the last pivot
column was stored twice), 18816975 (control/gauge frontier at c 1.6–4). Total ≈ 7.3 core-h (0.46 GPU-h eq).
GPU: 0.
