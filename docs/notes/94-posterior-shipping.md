# Slot 94 (fresh explorer, round 6, theme: a redesign worth ≥ 0.5 MB): posterior shipping, and what any redesign must deliver

_2026-12-08. No code branch and no jobs: every family here died by reading or by arithmetic on numbers other slots
measured. CPU used: 0 core-hours. GPU: none, none requested._

## Answer
* **My claimed family, shipping a posterior instead of a point (variational MDL weights coded by relative-entropy /
  bits-back coding), was already bounded three ways, all under the bar.** The whole family's ceiling is ≤ 0.59 MB at
  high rate (0.254 b/w space-filling bound, note 39). The ideal gain at today's rate is ≤ 208 KB, against ≈ 340 KB of
  one-shot channel-simulation overhead (slot 48). The per-weight-precision part keeps ≤ 28 % after QAT, ≤ 75 KB (slot 66).
  Off-grid samples would also need int8 kernels, which cost hours. Dead.
* **The other families on my list died the same way** (table below). Each "redesign" route has already been bounded
  under 0.5 MB, by measurement or by arithmetic.
* **One useful by-product: a single number every redesign must beat.** At equal container bytes and equal run time, a
  redesign needs **≥ 1.07–1.10× effective parameters per container byte** (1.10–1.14× at s = 0.5). Put another way:
  equal function at ≤ 2.90–2.97 bits/weight instead of 3.17. No measured design reaches that at equal time (census,
  §2).

## 1. Families (written before reading; status after reading)
Exchange: 0.5 MB = 0.0112 bits/token at s = 0.73 (0.0164 at s = 0.5); container byte = 2 B of S.

| # | family (core principle) | ceiling on paper | status |
|---|---|---|---|
| 1 (claimed) | ship a posterior sample at KL cost (MIRACLE / bits-back weights), no grid, free per-weight precision | ≤ 0.55–0.59 MB textbook | **dead by reading**: slot 35 (55–343 KB before overhead), 48 (overhead 340 KB > ideal 208 KB), 66 (diagonal part ≤ 75 KB), note 39 |
| 2 | seeded random base + coded residual (zero-byte random capacity) | unknown | **dead by reading**: slot 10 arm E (PRNG-frozen MLP-up is worth r = 0.89 per shipped parameter, i.e. less than deleting it). A small base is only a dither of the grid, which is a quantiser change (closed) |
| 3 | train for the coder: loss weighted by the coder's per-token pass-through | ≤ 0.2 MB | closed by 09 / 67 (capacity already sits on CPU-hard rows) |
| 4 | precision vs parameters (int6/int8 at 0.6–0.75× params; Physics of LMs 3.3) | ±2 MB, sign unknown | closed by 28 / 45 / 46 / 51 / 67: the size term sets the effective precision. The ±15 grid lost about 1.7 MB at matched λ. Memorisation earns ≤ 2 bits/param, but a parameter must earn 7.7–8.5 bits |
| 5 | meta-learned online adaptation; fast weights across documents | 2–5 MB (held-out literature) | closed by 07 (in-sample: no drift, ≤ 15 KB/h), 10 / 55 (cross-document context), 84 (material seen earlier in the file is nearly free) |
| 6 | external pretraining text for generalisation at equal bytes | ≈ 0 | dead by arithmetic: 52 unique tokens per parameter in one epoch, so the model is limited by capacity, not data; extra text dilutes in-sample memorisation |
| 7 | hierarchical / bidirectional coding order (skeleton first) | ≈ 0 | dead: the chain rule gives no free lunch; any-order LMs are worse per parameter; 59 and 87 measured the concrete forms (worse) |
| 8 | decoder-side weight synthesis (dataset distillation, hypernetwork, training in the decoder) | negative | dead: one CPU core trains ≈ 0.2 epoch in 54 h; 12 / 87 (generated warm-up text); 10 (seeds) |
| 9 | depth : width at fixed bytes | ≤ 0.15 MB | below the bar: d/L = 12 is already deep and thin; 38 (no layer is redundant). It would need a 40 GPU-h ladder |
| 10 | memorisation economics on ladder rungs | none (measurement) | no lever: the in-sample objective plus the size term already trades memorisation against bytes; 28 (≤ 2 bits/param) |
| 11 | consecutive tied layers kept hot in cache (compute-for-capacity cheaper than its FLOP count, since the engine is bandwidth-bound) | 0.6–1.1 MB if r = 1.10–1.19 | dead by reading: under AttnRes a loop is worth only 0.09–0.22 of a unique copy, and from scratch it hurts (slot 25). Even at half the hour cost, the top-block loop is ≤ 0.27 MB |

## 2. Census: effective parameters per container byte, measured
The required ratio: r = exp(ΔCE/β), with ΔCE = 0.0112 bits/token and β = 0.124–0.168 bits/token per e-fold (slot 28,
from slot 08's real-scale tie). That gives **r ≥ 1.069–1.095** (s = 0.73), or **r ≥ 1.10–1.14** at s = 0.5.

| design at equal bytes | measured r (per container byte) | equal time? | source |
|---|---:|---|---|
| lattice codes (D4/E8) | textbook ≈ 1.08 before retraining; < 1 after QAT (D4: −550 KB) | yes | 23 |
| posterior / REC | ideal gain 208 KB (≈ 1.03) minus 340 KB overhead → < 1 | no (int8 kernels) | 35, 48 |
| ternary / ±3 wide | < 1 | no (2× matmul) | 51 |
| group / low-rank 2× wide | 0.72–0.76 | yes | 60 |
| product-key memory | 0.63–0.83 | yes | 81 |
| PRNG-frozen matrices | 0.89 | no | 10 |
| cycle-tied stack, plain residuals | 1.18–1.19 | **no: 2× FLOPs**, plus 26.5 h of transformer time | 10 |
| loop under AttnRes | 0.09–0.22 of a unique copy | +2.7 h per KDA pass | 25 |
| semantic dictionary codes | ≈ 1.03–1.07 (slot 52: −0.3…−0.65 % of transformer bits ≈ 0.004–0.009 bits/token; halves with size without a prior) | yes | 52 |
| hashed n-gram input tables | < 1 (−2.0 MB) | yes | 08 |
| word / morph units | < 1 | yes | 34, 86 |
| mixed precision (±15 rows) | keeps 10–13 % of its gain | yes | 46 |

Only two entries reach the band. The tied stack does so only at twice the transformer's run time; slot 45 has 5.3 h
of headroom, and freed hours cost 69–85 KB/h. Semantic codes reach it only at the smallest size, and only with a
prior; with a prior, slot 52 puts the realistic value at 0.1–0.3 MB.

## 3. Reading for the theme
Each route the theme names has already been bounded under the 0.5 MB bar:
* **Weight bytes spent differently:** every alternative in §2 is below r ≈ 1.07 at equal time.
* **The 54 h spent differently:** compute-for-capacity buys 25–50 KB/h (25, 56, 69). Freeing hours costs 69–85 KB/h
  (21, 10). All 5.3 spare hours, sold at the best price, are worth ≤ 0.45 MB (45).
* **A different division of labour with the coder's online learning:** online learners reach only material already seen
  in the file, and that material is nearly free (84). The 0.07 bits/token int4 gap sits 98 % on novel 12-grams (89),
  which no online learner reaches. Dynamic evaluation finds no drift in-sample (07).
* **What is shipped:** posterior, seed, generator and dataset are all dead; shipping once is slot 95's family.

On this evidence the line moves only with more effective capacity per byte at equal time (+7–10 %). No known
architecture, code or quantiser change delivers that here. The one lever measured to scale is training compute (68):
≈ 0.2 MB per doubling at ≈ 500 A100-h.

## 4. What I would try next (not requested)
Nothing in the redesign space clears the bar on current evidence. If a ladder screen is ever spent on a redesign, the
census gives the pre-registered line: the arm must show **r ≥ 1.07 per container byte at equal engine time** on the
slot-33 ladder, or it is dead.
