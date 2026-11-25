# Slot 59 (fresh explorer): within-article layout — negative

Branch `exp/59-layout` (worktree `$HP_WORK/wt/59`), code `harness/explore59/` (`prep59.py`, `train59.py`, `run59.sbatch`,
`an59.py`). Evidence `$HP_WORK/runs/59-layout/` (data, arms, `an59.out`). GPU job 18479972 (1.95 GPU-h, 2026-259). CPU: minutes.

## Path to the claim
1. First pick, integer-arithmetic transformer inference sold to an hour buyer: slot 08's family (and the leader already
   runs int8 activations/KV). Withdrawn before work.
2. Non-weight program bytes (≈ 395 KB of S): slot 11 measured them exactly, ≤ 16 KB reachable. Dead by reading.
3. Census percentages coded as counts over a known denominator: the leader's census number coder already does it
   (`src/readalike_prepr/censblock_zahl.h`, `Gitter` 'p'/'r'/'m'). Dead by reading.
4. Claimed: move each article's summary blocks (category lines; B2: also interwiki lines) from the end to right behind
   the title line, so the body is coded with the page's facts in context.

## Facts (exact, slot 09's coder dump 18364229, articles 18.93–49.6 MB of the stream, 5,732 documents)
| class | stream bytes | leader's final cost |
|---|---:|---:|
| body | 29,439,557 | 4,948,526 B |
| title lines | 68,547 | 12,435 B (17 bits/title) |
| category lines (24,548) | 534,906 | 20,623 B (6.72 bits/line) |
| interwiki lines (27,553) | 480,580 | 43,151 B |

Bar: ~360 k category lines in the article zones ⇒ 0.3 MB of S needs ≥ 6.5 bits saved per moved line.

## Test (pre-registered, board/log.md 2026-11-25 slot 59 entries)
Small byte LMs (RoPE, ReLU², d 128 × 4 layers = 0.85 M params, 36 stream bytes/param; one size check at d 192 × 6),
per-document windows 2,048 / stride 1,024, no cross-document context, 16 epochs, in-sample bits by byte class; layouts
are line permutations of the same documents. "-pre" arms put the previous page's category lines in front of each
document as unscored context in both layouts (a stand-in for PPMd's cross-page statistics, which would make categories
at the top cheaper in the leader).

| pair | seed 0 | seed 1 | mean (bits / moved category line) |
|---|---:|---:|---:|
| B1-pre vs A-pre (pre-registered) | +5.31 | −9.52 | **−2.10** |
| B1-pre vs A-pre, d 192 × 6 | −13.25 | | −13.25 |
| B1 vs A (no prefix) | +19.75 | −12.63 | +3.56 |
| B2 vs A (no prefix) | +17.70 | −6.39 | +5.65 |

Positive = hoisting saves. The hoisted category lines themselves always cost +1.1 … +1.7 bits/line more; the body term
carries all the seed noise (two seeds of one layout differ by 0.2–1.0 % of in-sample bits, final LR floor 5 %), so the
test resolves body effects only above ≈ 0.5 %. Kill line met (mean < 6.5 bits/line and within 2× the seed spread); the
larger model is clearly negative. Converted at 0.77: −73 KB (d 128) and −459 KB (d 192).

## Reading
The chain rule wins here: what the body would gain from knowing the categories early is about what the categories
then cost to code without the body, and the window-limited model shows no systematic advantage for either order. In the
leader the topical start of a document is also already supplied for free by link-context rows and the PPMd prior.

## What it would take / what next
Nothing in this family. A cleaner small-scale measurement would need LR decayed to ~0 and ≥ 4 seeds; not worth it given
the larger-model point. Remaining families on my list are taken or below 0.3 MB (board/slots/59-int-kernel.md).
Method note for others: in-sample small-model A/Bs here have ~0.5–1 % seed noise at the last epoch; pre-register a
seed count that resolves the effect you need.
