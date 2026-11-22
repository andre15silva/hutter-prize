# Slot 24 — the real proxy slope (how much of the transformer's CE change reaches the coder)

_Status 2026-11-21T16:15Z. Code: `exp/24-proxy-slope` (worktree `$HP_WORK/wt/24`, `harness/analysis/l1_slope*.py`),
build source `exp/24-build` (= exp/09-l1dump + slot 04's loader patch, commit 4249601). Evidence:
`$HP_WORK/runs/24-slope/` (dumps, `analysis/s10.{json,report.txt,slopes.json,rerank.txt}`). Updated 2026-11-22T05:30Z
with the 30 % runs (section 8)._

## Answer
* **Measured slope s = 0.78** (pooled over the three uniform-grid size-term arms, articles 18.9–49.6 MB, 95 % bootstrap
  CI 0.758–0.796), not 0.93. Per arm: p2l2x20 0.755, l3x20 0.781, p2l26x 0.786, sgn2 0.727, l1x20 (CE better) 0.851.
  Flat over 10-MB sub-ranges (0.77 / 0.78 / 0.78).
* **The coder does not absorb most of the change.** Slot 04's prefix result (+768 / +1,748 B) only looked small because
  the transformer is off in the first 13.02 MB (metadata blocks); its whole delta came from 2.0 MB of text start, where
  s is 0.65–0.78.
* **Full-stream extrapolation: s = 0.77, systematic band 0.71–0.83** (see section 4). **30 % update (section 8):**
  l3x20 0.768 over 18.9–150 MB (no trend), sgn2 drifts to 0.703; uniform-arm central value 0.765; p2l2x20 −132 KB.
* **Re-ranked frontier:** p2l2x20 −126 KB (band −149…−86), l2x20 −89, p2l26x −80, l2x40 −58, l3x20 +26 (proxy had
  −33 / −11 / +61 / +54 / +218). **Best container p2l2x20: S ≈ 93,263,000 B ± 30 KB, extrapolated. No arm is
  anywhere near the award line** (−934 KB needed). The λ optimum moves only from ≈ 5.2e-9 to ≈ 5.7e-9.

## 1. Slot 04's loader result, checked
`runs/04-qgap/loader-test/<arm>/enc.env`: all three runs at rev 65df74e, `stop=15032100`, identical `ref_prefix.bin`
(sha256 5a26950f…), extracted container sha256 = the arm's container, compared quantity = `stream.bin` − 5-B header.
Deltas +1,748 B (l3x20) and +768 B (p2l2x20) are right, and the shipped control matches slot 09's control 18364229 at
all 301 common checkpoints. **But every checkpoint up to 13,026,820 is identical in all three runs; the first
difference is at 13,027,820** (+26 / +9 B). The transformer is gated off in the metadata blocks (first 13,023,920
positions), so the prefix held 2.0 MB of transformer-coded text, not 3 % of the stream. Measured on the same bytes in
this slot's dumps (zone "text start", 13.0–15.3 MB): p2l2x20 transformer +1,094 B, coder +853 B (s 0.78).

## 2. Method
* Builds 18398052–057: `ltbuild.sbatch` from `exp/24-build`, defines `-DL1_HARNESS=1 -DL1_DUMP=1
  -DFX_WEIGHTS_FNV=<fingerprint>`; one build per container (ship = the shipped container through the same switch).
* Runs 18398058–063 (`l1run.sbatch`, 1 pinned core, 2 allocated): every stream byte's exact final cost and the cost of the
  same coded bits under the transformer alone, fxcm and PPMd (slot 09's 24-B record). Ship, l3x20, sgn2 to 30 %;
  p2l2x20, l1x20, p2l26x to 10 % (49,605,930 B, the stop of slot 09's reference).
* s = Σ Δfinal / Σ Δtransformer over the same transformer-live bytes. Σ final / 8 equals the coder's checkpoint output
  (8,333,072.2 vs 8,333,072 B for p2l2x20). Uncertainty: block bootstrap over 1-MB units, plus sub-range spread.
* **Control:** the ship dump is byte-identical to slot 09's dump 18364229 over all 49,605,931 records (`cmp`), and
  115/115 `stream_rate.tsv` window ends are exact. So the loader switch and the merged build change nothing.
* Only the transformer channel changes: Δ PPMd = 0 exactly; Δ fxcm = +2…+112 B (fxcm sees a little of the mix), and
  Δ final on transformer-off bytes is 0.0–0.1 B.

## 3. Results (10 % prefix; B = bytes; dCE region = transformer Δ bits per live byte in the articles)
| arm | strict ΔCE (full) | dCE region (ratio) | Δ transformer B | Δ coder B | s articles [95 % CI] | text start | redirects |
|---|---:|---:|---:|---:|---|---:|---:|
| p2l2x20 | +0.008642 | +0.00829 (0.96) | +36,153 | +27,646 | 0.755 [0.731, 0.778] | 0.78 | 0.84 |
| l3x20 | +0.021225 | +0.02011 (0.95) | +88,720 | +68,691 | 0.781 [0.763, 0.797] | 0.65 | 0.75 |
| p2l26x | +0.015994 | +0.01527 (0.95) | +67,535 | +52,688 | 0.786 [0.766, 0.804] | 0.63 | 0.78 |
| sgn2 | +0.054938 | +0.05159 (0.94) | +226,528 | +163,937 | 0.727 [0.711, 0.741] | 0.55 | 0.77 |
| l1x20 | −0.002830 | −0.00248 (0.88) | −11,134 | −9,368 | 0.851 [0.816, 0.888] | 0.34 | 0.87 |

The region's ΔCE is 0.94–0.96 of the full-package ΔCE, so the region is representative in the transformer's own terms.

**By zone/line class (articles):** prose lines (70 % of bytes) s = 0.78 (p2l2x20) / 0.81 (l3x20) / 0.75 (sgn2);
structure lines (lists, tables, templates, headings: lines starting with `* # : ; | ! { } = < -`) s = 0.69 / 0.69 / 0.67.
Text start 0.55–0.78, redirect block 0.75–0.87.

## 4. Extrapolation to the full stream
dS = s · ΔCE_strict · N / 8 + 2 · ΔC (N = 487,298,491). Central s = 0.77; band 0.71–0.83, made up of:
* statistical: ±0.02 (bootstrap);
* arm-to-arm: 0.73–0.79 for the positive-ΔCE arms;
* unmeasured zones: calendar block, articles 2 and the five end classes hold ~37 % of the output. If their s lay
  anywhere in 0.55–0.95, the full-stream value would move by at most ±0.06. The 30 % runs test the drift up to 150 MB.

Re-ranked (`l1_slope_rerank.py`, s = own arm's value or the pooled 0.778):

| arm | ΔCE | ΔC B | proxy 0.93 KB | **measured KB** | band KB | S |
|---|---:|---:|---:|---:|---|---:|
| **p2l2x20** | +0.008642 | −261,527 | −33.5 | **−125.6** | −149…−86 | **93,263,326** |
| l2x20 | +0.008340 | −241,925 | −11.4 | −88.7 | −123…−62 | 93,300,301 |
| p2l26x | +0.015994 | −422,761 | +60.5 | −79.8 | −154…−37 | 93,309,161 |
| l2x40 | +0.012032 | −313,944 | +53.7 | −57.7 | −108…−20 | 93,331,210 |
| p2l15x | +0.002412 | −55,416 | +25.8 | +3.5 | −7…+11 | 93,392,418 |
| l3x20 | +0.021225 | −492,147 | +218.1 | +25.8 | −66…+89 | 93,414,741 |
| shipc-l2x / shipc-l3x | | | +51 / +122 | +36 / +66 | | |
| shipcont / qat5-l3x | | | +200 / +275 | +213 / +214 | | |
| l1x20 | −0.002830 | +241,189 | +322.1 | +335.7 | | 93,724,659 |
| sgn1 / sgn2 | | | +588 / +1,644 | +581 / +964 | | |
| qat5-ctl / qat5-l0 | | | +909 / +946 | +969 / +1,012 | | |

Parent2 λ bracket with the measured slope: quadratic optimum λ ≈ 5.7e-9, dS ≈ −129 KB (= p2l2x20 within noise).
**Award line: dS ≤ −933.9 KB. Nothing comes close.** The arm with the largest CE change (sgn2) is still +964 KB.

## 5. Mechanism: who absorbs a worse transformer
Article bytes binned by the better CPU expert's cost on the true byte, min(fxcm, PPMd), and by which of the two it is
(p2l2x20 / l3x20 / sgn2; share of Δtransformer → slope in the bin):
* **fxcm confident** (p > 0.9; 39 % of bytes): only 2.6–2.8 % of Δtransformer; s = 0.1–0.26. When fxcm already knows
  the byte, the final mix barely moves.
* **fxcm medium** (p 0.25–0.9, i.e. 0.15–2 bits; 18 % of bytes; ~17 % of Δ): s = 0.25–0.46. Most of the absorption
  happens here.
* **fxcm best but unsure** (2–4 bits, > 4 bits; 20 % of bytes, ~54 % of Δ): s = 0.50–0.63 and 0.74–0.83.
* **PPMd best** (23 % of bytes, ~27 % of Δ): s ≈ 1.0–1.2 when uncertain (> 1 bit). There a worse transformer costs
  *more* than its own loss: the mixers, SSE and BITLSTM lean on it and nothing else is good.
* By the shipped transformer's own cost: s ≈ 0.70–0.76 on confident bytes (< 0.15 bits), 0.77–0.81 on 1–4-bit bytes. On bytes the
  shipped model finds very surprising (> 4 bits), all QAT arms are *better* (Δ negative), which is consistent with
  quantisation flattening the distribution.

So s < 1 because fxcm (the bank's text model) covers part of the transformer's errors on text it partly predicts. It is
not ≪ 1, because the transformer's loss sits on bytes neither CPU expert predicts. Structure lines absorb more (0.69)
than prose (0.78), in line with fxcm being stronger on repetitive markup.

## 6. Falsification
* **Build or loader artefact:** ruled out. Same rev for all six builds, only the FNV define and the container differ;
  the ship build reproduces the reference dump byte for byte (49.6 M records, all four cost fields).
* **Prefix artefact:** the slope is flat over 19–30, 30–40 and 40–49.6 MB (0.75–0.79 per arm), and the region's ΔCE is
  0.95 of the full-package ΔCE. It differs by zone (text start lower, prose higher than structure), so a stream with
  more prose late on would push s *up* towards 0.80. Not yet covered: 49.6–501 MB. **30 % runs (18398058/059/060)
  pending** will give 49.6–150 MB for l3x20 and sgn2.
* **Nonlinearity:** s does not grow with |ΔCE| (p2l2x20 0.755 at +0.0086, l3x20 0.781 at +0.021, sgn2 0.727 at
  +0.055). l1x20 (CE better) has s = 0.85: gains are passed on a little more fully than losses.
* **What would overturn it:** a full L2 run whose S differs from 93,263 ± 30 KB, or a late-stream zone with s far
  outside 0.55–0.95 (calendar block, census pages).

## 7. Consequences and next experiment
* Every transformer CE result was overvalued by ~0.93/0.78 = 1.19×; container bytes are relatively worth more.
  New break-even: 100 KB of container = 0.0042 bits/token (was 0.0035). Use **s = 0.78** in the proxy from now on:
  ΔS = 0.78 · ΔCE · 60,912,311 + 2 · ΔC.
* The QAT/λ frontier gains about 90 KB from this, and that is all. A higher-λ QAT sweep is **not** justified: the
  optimum hardly moves (5.2 → 5.7e-9), and l3x20 and p2l26x are already past it.
* **Next:** an L2/L3 full compression of the p2l2x20 container with the exp/04-loader build (~60 h on 1 core: 2 cores ×
  60 h = 120 core-h, plus a decode for the round trip, which first needs ltrun's decoded-file write fixed). Expected
  S ≈ 93.26 MB, i.e. −126 KB.

## 8. Update: 30 % runs (2026-11-22)
Jobs 18398058 (ship), 18398059 (l3x20), 18398060 (sgn2) to 149,819,930 B (29.9 %); analysis job 18408277
(`analysis/s30.{json,report.txt,slopes.json}`). Control: 299/299 `stream_rate.tsv` window ends exact.

| arm | 10 % s | **30 % s [95 % CI]** | 10-MB sub-ranges 49.6–150 MB | region ΔCE / full ΔCE |
|---|---:|---|---|---:|
| l3x20 | 0.781 | **0.768 [0.760, 0.775]** | 0.746–0.787, no trend | 1.06 |
| sgn2 | 0.727 | **0.703 [0.695, 0.710]** | 0.659–0.714, flat after 60 MB | 1.05 |

* By zone (l3x20 / sgn2): 49.6–75 MB 0.758 / 0.700; 75–100 MB 0.762 / 0.689; 100–125 MB 0.772 / 0.690;
  125–150 MB 0.765 / 0.705. Prose 0.780 / 0.708, structure 0.722 / 0.682. The mechanism bins are unchanged.
* The per-token CE change in 49.6–150 MB is 5–6 % *above* the full-package average (it was 4–6 % below in the first
  10 %). The slope does not follow that: s is a property of the mix, not of how hard the text is.
* Adjusted values: the uniform-arm slope scales by 0.768/0.781 = 0.983, so the pooled value is **0.765** and
  p2l2x20 is 0.742 (own 10 % value × 0.983). Re-ranked (`analysis/s30adj.rerank.txt`): **p2l2x20 −132 KB
  (S ≈ 93,256,600)**, l2x20 −95, p2l26x −93, l2x40 −67, l3x20 +9, sgn2 +883. λ optimum 5.75e-9 (−137 KB). The band
  stays 0.71–0.83 for the uniform arms; rate-aware-scale arms (sgn*) sit lower, at 0.70.
* Still unmeasured: 150–501 MB (calendar block, articles 2, end classes). The L3 run of p2l2x20 (jobs
  18403024/025) is the direct test.
