# Slot 89 (fresh, round 5, theme: the int4 gap): anatomy of the gap, and why the cheap ways back are shut

_2026-12-08. Branch `exp/89-int4-gap` (worktree `$HP_WORK/wt/89`, `harness/slot89/`). Evidence `$HP_WORK/runs/89-gap/`.
CPU only (jobs 18650389, 18650446 (void: fingerprinted engine), 18650521, 18650658, 18650677, 18650856; ≈ 12 core-hours).
No GPU used. Slot 90 holds the other half of the theme (non-weight share, continuous corrections on frozen codes:
`docs/notes/90-gap-anatomy.md`); the two slots reach the same verdict by different data._

## Verdict
**Dead at the 0.3 MB bar.** The int4 gap is a uniform ≈ 5 % relative loss on novel text, spread over every position,
document and byte kind. It is not a rounding residual of the parent: QAT ends ~4× further from the parent than rounding
would put it. Along the ±7 QAT frontier, CE falls roughly linearly with container bytes (0.02–0.05 bits/token per MB),
and the ±15 grid lies on the same line, so the gap is paid for in bytes however they are arranged. The only zero-byte
lever I found with a real, measurable first-order slope, the row scales of the fixed codes, is curvature-limited to
≈ 0.001 bits/token (≈ 45 KB of S) on the entry's own engine. A small free add-on for the main line at most.

## What I did not assume
* That the gap is spread evenly over tokens or weights, or that the coder prices it at the generic s.
* Slot 72's reading that the gap is "the price of the container's bits" (tested below against the frontier).
* That "quantiser changes lose after retraining" covers changes that keep the codes (scales, level tables).
* That the bf16 parent is the right reference (QAT may be a different network rather than a rounded parent).

## 1. Where the gap sits in the text (job 18650389, `tokgap.py`)
Slot 45's per-token strict losses on s33-k40 (6,292,356 rows: p2l2x20 int4 1.41751, parent2 bf16 1.34719, gap 0.0703),
mapped to coder-stream offsets (100 % verified).

| split | finding |
|---|---|
| position in document | relative gap 4.9–5.7 % from row 256 on; 6.7–9.9 % in the first 256 rows (2 % of rows) |
| documents | per-document relative gap p10/p50/p90 = 3.8 / 5.3 / 9.2 %; the worst-documents' 25 % of rows hold 26.5 % of the gap |
| byte kind | code bytes 5.1 %, letters 6.2 %, digits 5.2 %, markup 5.9 %, spaces 5.3 % relative (code bytes: 38 % of rows, 64 % of the gap) |
| repeats | novel 12-grams: 93 % of rows, **98.0 % of the gap**; 12-grams already seen in the document: 6.6 % of rows, 1.3 % |
| difficulty (mean of both losses) | rows at 1–8 bits: 33 % of rows, 78 % of the gap; relative gap falls with difficulty (24 % on near-certain rows, 1.3 % above 8 bits) |

The pre-registered kill line (a class with ≤ 25 % of rows carrying ≥ 50 % of the gap) is met: nothing targets it. The
gap does not sit on material the match model or SEMCACHE could cover, so the coder will pass it on at the usual rate
(slot 24: 0.75–0.85 for rate-driven CE changes).

## 2. Rate–distortion audit of the existing arms (no new runs)
| arm (20 epochs unless noted) | container MB | strict bits/token | note |
|---|---:|---:|---|
| l0 (λ 0, 5 ep) | 4.419 | 1.39797 | ±7 grid, no size term: gap 0.050 to its parent |
| l1x20 / l2x20 / l3x20 | 3.986 / 3.503 / 3.252 | 1.40224 / 1.41341 / 1.42630 | recovery parent 1.34766 |
| p2l15x / p2l2x20 / p2l26x | 3.689 / 3.483 / 3.322 | 1.40748 / 1.41371 / 1.42107 | parent2 1.34495 |
| ctl / h1q15 (5 ep, λ 2.7e-9) | 4.384 / 5.564 | 1.39852 / 1.37519 | ±7 vs ±15 at equal λ |

* At the operating point the size term costs only ≈ 0.017 of the 0.069 gap; ±7 QAT with no size term already sits
  0.050 above its parent.
* CE vs bytes is close to linear, not the 2^-2R of rounding noise: −0.023 bits/token per MB (3.5 → 4.0 MB), −0.051
  (3.25 → 3.5 MB), and the ±15 grid continues the ±7 line (−0.020 per MB from ctl). A pure-noise gap would shrink
  ≈ 2.4× faster per byte (b = 2 ln2 · 8/N per byte).
* Arms with a different quantiser or recipe, against the uniform frontier at equal bytes: l2x40 on it (0.000), m46d3x20
  (±3 on MLP-down) −0.0012, b80w (Muon wd 0) −0.0032, b80qw −0.0025, sgn1 +0.0043, sgn2 ≈ +0.02. Bytes set the loss;
  how they are arranged moves it by ≤ 0.004.
* **QAT is not a rounded parent** (`wdiff.py`): relative error energy of the QAT weights against the parent 10.7 %
  (p2l2x20) vs 2.5 % for round-to-nearest of the parent on the same scales; only 32 % of codes equal RTN(parent). It
  grows with λ and length (λ 0, 5 ep: 3.6 % / 53 %; l1x20 7.6 %; l3x20 13.1 %; b80w 8.8 %).
* Code histogram (b80w e20): 0 26 %, |q| = 1 0.1 %, 2 41 %, 3 2 %, 4 14 %, 5 6 %, 6 3 %, 7 8 %. The size term empties
  ±1 and ±3, 8 % pile up at the clamp, and ≈ 3 % of latents sit beyond it with no task gradient (LSQ zeroes it there).

This supports slot 72's conclusion by a different route and sharpens it: the gap behaves as lost capacity bought back
at a nearly constant price per byte, not as noise that a smarter quantiser could shape away. It also explains why
quantiser changes lose after retraining: retraining re-finds an equilibrium whose quality is fixed by the bytes.

## 3. Zero-byte levers on the fixed codes (exact full-package gradient)
Slot 48's exact full-package gradient of p2l2x20 (`runs/48-wcode/grad-full/grad.pt`; two disjoint group sets for a
split-half check).
* **Level tables** (`levelgrad.py`, `lutbound.py`): moving a level by one step for all weights of a tensor has
  systematic first-order slopes (split-half sign agreement 95 %): the ±2 level wants outward (−0.0166 bits/token per
  step, the price of the emptied ±3), ±7 outward (−0.0014), ±5/±6 inward. Σ|slope| over tensors and levels = 0.041 per
  step: ≤ 0.002 bits/token if the optimal shift is ≤ 0.1 step, which is where the curvature measured below puts it.
  Non-integer levels would also need new engine kernels (int16 accumulators allow |level| ≤ 10). Not pursued.
* **Row scales, codes fixed** (`scalegrad.py`): g_r = Σ_c g_rc·deq_rc. Σ|g_r| = 0.57 bits/token per unit relative change,
  split halves correlate 0.996. LSQ trains scales with Σ g·(round(x) − x), so nothing had fitted them to the fixed
  codes. A diagonal model calibrated on slot 03's c13 promised ≥ 0.007 bits/token.
* **Engine test** (`scalestep_tch.py` → upstream export chain → `row_ce_20`, slot 62's A19 fixture, 1,360,924 scored
  rows; base re-export byte-identical to the original container, sha 97ed942a…). Gradient steps s ← bf16(s·e^(−ηg)):

| variant | rows moved | first-order prediction | measured Δ bits/token | container Δ B |
|---|---:|---:|---:|---:|
| all rows, RMS 0.1 % | 227 | −0.0019 | **+0.0011** | −6 |
| all rows, −RMS 0.1 % (opposite) | 226 | +0.0019 | +0.0052 | +3 |
| all rows, RMS 0.25 / 0.5 / 1 / 2 % | 990 / 3,854 / 11,268 / 20,005 | −0.005 / −0.010 / −0.021 / −0.043 | +0.0144 / +0.071 / +0.31 / +1.13 | ≤ +58 |
| mlp.up only, RMS 0.2 % | 1,685 | −0.00052 | **−0.00053** | +2 |
| mlp.down only | 338 | −0.00016 | **−0.00016** | +18 |
| unembedding only | 26 | −0.00023 | **−0.00032** | +32 |
| attention only | 1,300 | −0.00062 | +0.00016 | +1 |
| embeddings only | 147 | −0.00021 | +0.00001 | 0 |
| mlp.up only, RMS 0.4 % / 0.8 % | 5,990 / 10,511 | −0.00137 / −0.00277 | −0.00089 / −0.00051 | +11 / +20 |
| mlp.down only, RMS 0.4 % | 989 | −0.00038 | −0.00045 | +15 |
| unembedding only, RMS 0.4 % | 66 | −0.00054 | −0.00040 | +12 |
| **up 0.4 % + down 0.4 % + head 0.2 %** | 7,005 | −0.00198 | **−0.00096** | +8 |
| up 0.8 % + down 0.4 % + head 0.4 % | 11,566 | −0.00369 | +0.00002 | +38 |

  Base (re-export) 1.424909 bits/token on the fixture (A19 documents, first 8,192 rows each). The engine is
  deterministic; differences between variants are paired, but the fixture is 0.28 % of the package, so values carry
  slice noise of order ±0.0001 against the full-package gradient's predictions.

  The gradient is right (the ± pair gives a first-order term of −0.0021 against −0.0019 predicted) but the curvature is
  ≈ 10³× the diagonal estimate on the rows with the largest gradients (unembedding, prior embedding, layer 0), and the bf16
  grid (0.4–0.8 % per step) is already past the optimum there. Where the curvature is mild (MLP up/down, head) the
  first-order prediction holds to within the slice noise.

## 4. What this means for S
* Token-targeted recovery: none (§1). Quantiser shape at equal bytes: ≤ 0.004 bits/token in every measured arm (§2).
* Codes-fixed row-scale refit: the best one-step version is −0.00096 bits/token on the fixture (MLP up/down and head, per-family step sizes; ≈ −43 KB of S at s = 0.73, ≈ −29 KB at s = 0.5, container +8 B); a second step with a fresh gradient might reach ≈ −0.0015 (≈ −65 KB). Zero bytes and zero run time, so it is a free add-on
  for the main line's final container, but below the bar. It needs a full-data gradient of the *final* weights
  (b80w_fin), or `harness/slot89/srefit.py`, a codes-frozen Adam refit of log-scales on the GPU (written, untested on a GPU;
  CPU only checks syntax). Cost ≈ 1–2 GPU-h (one pass over every 4th micro-batch group, then strict eval).
* Slot 72's statement stands in its refined form: the int4 gap is lost capacity priced per byte at a nearly constant
  rate; I found no component of it that is free.

## What I would try next (not in this slot's budget)
* Nothing in the int4 theme clears 0.3 MB on this evidence. The useful residue is the frontier fact: at equal bytes,
  *recipe* changes moved the int4 loss more than quantiser changes (wd 0: −0.0032 vs ≤ ±0.004 for every grid change).
  Slots 91/92 (training recipe) are where the gap's bytes are cheapest to recover.
