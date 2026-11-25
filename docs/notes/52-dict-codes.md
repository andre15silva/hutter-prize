# Slot 52 — dictionary code assignment co-designed with the transformer (fresh explorer)

Branch `exp/52-dict-codes` (worktree `$HP_WORK/wt/52`), code `harness/explore52/`, evidence `$HP_WORK/runs/52/`.
Log entries 2026-11-25 (slot 52) in `board/log.md`.

## What
The word transform gives each dictionary word a byte code: 80 one-byte codes (band 1), 3,840 two-byte codes
(band 2: 48 lead bytes × 80), 40,960 three-byte codes (band 3: 16 leads × 32 mids × 80) and 9,977 band-4 codes. The
transformer predicts these bytes one row at a time, so the code decides how P(word) factorises: the lead byte is a
class the network predicts first, and the class is also the main part of the word's representation as context.
Band 2's order comes from the hand-grouped cmix/phda `english.dic` (reproduced at run time from hints), band 3's from
upstream `dict_derive.cpp` (PPMI ±5 co-occurrence clustering for context models). Neither was chosen for the
transformer. This slot re-assigns ranks inside each band (same words, same code lengths: a bijection, zero shipped
bytes) and measures the transformer.

## How it was measured
* `codes.py`: exact parser / re-mapper of the coder stream (`pkg/neif2-full/pkg/ppmd-bytes.uint8`), CodeWord layout of
  `dictionary.cpp`; 0 inconsistent codes; remap → re-parse → inverse remap exact. Rows do not change, so total bits
  of two arms compare directly.
* `assign_proxy.py`: slot 22's proxy transformer (learned positions, LayerNorm, ReLU² MLP), trained in-sample on the
  real stream; bits by code role. "small" = d128 L4 (0.9 M params), 8 M rows, 10 epochs; "data-rich" = d128 L4 on
  40 M rows (≈ 44 rows/param, the leader has ≈ 50) for 16 epochs; "d256" = d256 L6 (4.8 M) on 40 M rows, 8 epochs.
* Assignments (`cluster_assign.py`): word vectors, then balanced k-means into the fixed shapes (band 2: 48 × 80;
  band 3: 16 groups × 32 × 80), members by frequency, band-2 classes on the shared leads 0xF0–0xFF matched to band-3 groups.
  * clu-left: PPMI-SVD of words at −1, −2; clu-sym: −2..+2;
  * **clu-hid**: the proxy transformer's own mean hidden state just before each word's lead byte and at its last byte
    (d256 L6 trained on rows 20–60 M), concatenated with the clu-sym vector (`--hid`).

## Results (in-sample total bits vs the current assignment, same seed; paired noise ≈ ±0.3 %)
Sensitivity (kill line 1, passed): a uniformly random re-assignment inside bands 2–4 costs **+4.4 / +4.1 %** (small),
**+1.4 %** (data-rich d128), **+3.3 %** (d256), **+2.2 %** with a prior. The current order is far from arbitrary and the
transformer cares.

Clustered assignments (kill line 2: ≥ 0.45 % at both sizes, 2 seeds):

| proxy | clu-left | clu-sym | **clu-hid** |
|---|---:|---:|---:|
| small d128, 8 M rows, 10 ep (s1 / s2) | −0.52 / −0.95 % | −1.87 / −1.07 % | |
| data-rich d128, 40 M rows, 16 ep (s1 / s2) | −0.07 / −0.97 % | −1.00 / −1.11 % | **−1.95 / −1.66 %** |
| d256 L6, 40 M rows, 8 ep, clip 1, lr 1e-3 (s1 / s2) | | −0.46 % | **−0.87 / −0.77 %** |
| **with a PPM-C prior**, d128, 20 M rows, 16 ep (s1 / s2) | | **−0.37 %** (no prior −0.96 %) | **−0.74 / −0.55 %** |
| **with a PPM-C prior**, d256 L6, 20 M rows, 8 ep | | | **−0.65 %** |

Noise: members shuffled inside every 80-block (a no-op for the factorisation) gives −0.29 % / +0.24 % held-out, so
paired noise is ≈ ±0.3–0.5 %. Unclipped lr 2e-3 runs at d256/d384 and one d128 seed diverged and are not used.

Where the gain sits: band-2 lead bytes (−1.2..−2.0 % of all bits) partly given back on band-2 last bytes (+0.9..+1.8 %),
band-3 lead bytes (−0.9..−1.0 % for clu-hid only), and, without a prior, the *other* rows (−0.4..−0.8 %: the code is
better context). With a prior the spill-over onto other rows is gone.

Two effects decide the estimate:
* **The prior absorbs most of it.** The coder's transformer gets PPMd's per-byte distribution as input and in its
  head. PPM is nearly invariant to a relabelling of whole words (stand-in PPM alone: 2.789 / 2.785 / 2.812 bits per row
  for current / clu-sym / random). With the stand-in prior the gain falls by ≈ 60 % (clu-sym −0.96 → −0.37 %, clu-hid
  −1.8 → −0.65 %). The real PPMd (order 25, tuned) is stronger than order-5 PPM-C, so it likely absorbs more.
* **Size.** Without a prior clu-hid halves from d128 to d256 (−1.8 → −0.82 %, clu-sym −1.05 → −0.46 %). With the prior it held (−0.65 % at both),
  but that is one point per size.

**Implied S (weak):** −0.3..−0.65 % of transformer bits ≈ 0.004–0.009 bits/token; at 0.47 MB per 0.01 bits/token and
the 0.51 pass-through for gains on hard bytes (lead bytes are hard), **≈ 0.10–0.30 MB**, before CM-side effects (the
CM models see the same codes; the current order was tuned for them) and the dictionary's description cost (+4.5 KB
by xz, members alphabetical inside blocks). Central guess ≈ 0.15–0.2 MB: below this round's 0.3 MB bar.

## What it would take to ship
* Port the preprocessor's hard-coded dictionary codes. A C40 package build with a re-ordered `english.dic`
  (`build_package52.sbatch`, job 18477296) stops at the page-anchor check, and its coder stream is 505,955,827 B instead
  of 501,062,281 B: rules and anchors carry literal codes (≈ 900 byte-pair literals in `rule_stages.h` /
  `computed_values.h` and the anchor definitions). A translation table applied to those literals is mechanical but large.
* `dict_derive.cpp` must produce the new order from enwik9 (or the hints must carry it; ≈ 3–50 KB, paid once in comp9).
* A new training package (full: 6.3 h CPU, 245 GB), a transformer retrained from scratch, then L1/L2.

## Next
1. Cheapest decisive step: the real PPMd prior for the new order on the C40 probe (needs the literal port above, then
   `build_package52.sbatch` with `PREFIX=40000000`, ≈ 1 CPU-h), then slot 34's B proxy on real priors, current vs
   clu-hid, 2 seeds (≈ 1 GPU-h). Kill if < 0.4 % in-sample.
2. If it passes: a slot-33 ladder rung from scratch at the C40 scale (≈ 40 GPU-h; lead submits).
3. Better assignments are possible: clu-hid used one proxy model's hidden states; vectors from the leader's own
   transformer (pre-lead hidden state) are the natural next source.
