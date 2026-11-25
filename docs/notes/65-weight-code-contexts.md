# Slot 65 (fresh explorer): structured lossless model of the int4 weight codes — dead

Branch `exp/65-wctx` (worktree `$HP_WORK/wt/65`), script `harness/slot65/s65_varctx.py`, evidence
`$HP_WORK/runs/65-wctx/` (job 18481700). CPU < 0.05 core-h. GPU: none.

## What was questioned
The lead asked this round to question a number the main line uses. This slot took "today's int4 container costs
3.0 bits/weight": the container is paid twice, so 0.1 bit/weight over 9.24 M weights is ~0.23 MB of S. Hypothesis:
the codes are heteroscedastic (wide and narrow rows, columns, hidden units), and a per-tensor symbol model wastes about
(2s)^2 / (4 ln 2) bits/weight, s = spread of log-std over rows x columns. Lossless, bit-exact, no retraining.

## Result
1. **Killed by reading first.** Slot 03 (docs/notes/03-weights-stream-anatomy.md §1.2) had already shown that the shipped
   NP2 coder conditions on 24 adaptive "width bucket" contexts built from row and column magnitude sums (3.1758 b/w,
   11 KB above the static entropy of its own contexts), and that oracle per-row / per-column histograms save only
   67 / 55 KB per copy. The real number is 3.18-3.21 b/w, not 3.0, and it is at the entropy floor of these codes.
2. **Then measured** (exact, all 155 int4 tensors of the shipped container, static ideal code lengths, table cost not
   counted, i.e. upper bounds on any gain), against the shipped coder's static bucket entropy 3.1665 b/w (3,657,864 B):

   | model | b/w | Δ bytes per copy |
   |---|---:|---:|
   | order-0 per tensor | 3.1799 | +15,465 |
   | leave-one-out row x column RMS, 8 x 8 buckets | 3.1528 | **−15,885** |
   | leave-one-out log(row x col scale), 32 buckets | 3.1617 | −5,599 |
   | per-row histogram (oracle) | 3.1180 | −56,046 |
   | per-column histogram (oracle) | 3.1278 | −44,659 |

   Kill line (pre-registered): −140 KB per copy. The best scale-context model is ~9x short; ≤ ~32 KB of S over both
   copies even with free tables. The codes are nearly homoscedastic once the width buckets are used (the size term and
   per-row scales already normalise them). Cross-matrix unit contexts (an MLP unit's up row predicting its down column)
   are bounded by the column oracle and were not run.

## The rest of my list (written before reading; what reading did to each)
* Constructive once-paid fine bits (comp9 recomputes the LSB from coarse codes + enwik9): slot 12's family (63, 21, 26, 30
  withdrew the same pick); slot 31 measured data-driven LSB predictors at 52-53 % agreement.
* Integer transformer kernel to buy hours: slot 08's family; the engine already runs int4 x int8 `vpmaddubsw`.
* Slot 28's width optimum re-measured: slot 64 (as per-layer allocation). A parabola through 28's points puts the uniform
  optimum at ~0.92x params; within the 5.3 h spare, a bigger net is ≤ 0.1 MB anyway.
* Coder pass-on 0.77: re-measured by slot 24 to 30 % of the stream (0.768, flat over 13 x 10 MB, no trend). Solid.
* New inserted context-row classes: slot 54 (and 61).
* comp9-trained second model shipped once: ≤ 0 (1 M params = 0.375 MB once vs ≤ 0.2 MB mixing gain).
* Program bytes outside the container: slot 11 measured ≤ 16 KB.
* Per-article preprocessor-variant choice: ≤ 0.25 MB; 53's per-document view selection was ≈ 0.

## What I would try next
Nothing in this family. The container's coder is at its entropy floor; any bytes left in the weights must come from
changing the weights (the main line's QAT and size term, or slot 66's per-weight precision), not from recoding them.
