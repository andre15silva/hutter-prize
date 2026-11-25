# Slot 53 (fresh explorer): stream coverage, then a same-weight self-ensemble — both dead

Branch `exp/53-selfens` (worktree `$HP_WORK/wt/53`), code `harness/explore53/`. Evidence `$HP_WORK/runs/53-views/18477254/`.
CPU used: 1.2 core-h (job 18477254). GPU: none.

## F1 — which stream bytes the transformer does not predict (killed by accounting)
Premise: a ≈ 797 MB stream against 487 M transformer tokens means ≈ 300 MB coded without the network. Wrong: the coder
stream is 501.06 MB, and the transformer predicts all of it except the gate, the two metadata blocks (first 13,023,920
positions). Exact payload of the gate from upstream `doc/stream_rate.tsv`: metadata block 1,066,919 B, census metadata block
1,449,957 B (2.52 MB of 85.42 MB). The first is measured by slot 09 (typed models < 100 KB of headroom; it is "when was the
page last edited"); the second is census values coded as residuals against a ridge regression and the 8 nearest places.
A 3–10 % cut by a transformer on numeric residuals is 0.05–0.15 MB, under the round's 0.3 MB bar. Numbers in prose
(2.0 % of payload, 1.44 bits/digit) fail the same way.

## F2 — self-ensemble of the shipped transformer over a second input view (killed by measurement)
Idea: same weights (0 bytes), view B reads the same rows differently, mixed with view A, paid with freed hours.
Measured with slot 03's faithful row evaluator (2.0 engine, deployed numerics, true PPMd priors) on the C40 fixture
(300 documents, 1,423,022 scored rows); `row_view.cpp` dumps p(target) per scored row per view, `mix53.py` mixes
−log2(λ pA + (1−λ) pB) with λ per position bucket fitted on alternate documents (cross-fitted), plus an online mixer.
The control reproduces slot 03 (1.385997 bits/token; carry-2048 1.393456).

| view B | alone | mixed with A (cross-fitted) |
|---|---:|---:|
| previous document carried in (2,048 / 512 rows) | 1.3935 / 1.3917 | −0.039 % / −0.027 % |
| PPMd prior p^0.5 / p^2 | 1.4415 / 1.4534 | −0.016 % / −0.009 % |
| match channel off | 1.4228 | −0.013 % |
| flat prior; restart every 512 / 1,024 rows | 1.78 / 1.74 / 1.58 | ≈ 0 |
| reference: independently trained model of equal size (slot 40 stk1) | 1.3928 | **−0.851 %** |

Kill line was 0.6 %. The best same-weight view is worth ≈ 25 KB of S before ≈ 18 h of second pass. The screen is sensitive
(−0.85 % for different weights): the diversity of an ensemble lives in the weights, which cost bytes twice (slot 26).
Per-document selection of the view (encoder flag, decoder runs one view) is also ≈ 0: oracle −0.023 % before the flag,
+0.016 % after it.

## What I would try next
Nothing in this family. For the project: an ensemble needs different weights, so it only pays if a second weight set is
almost free in bytes *and* time; neither exists. Ideas left on my list are below 0.3 MB (pinned title memory is slot 54's
arm B; encoder-sent draft-run hints that let the decoder batch like the compressor are a variant of slot 08, worth
hours, not bytes).
