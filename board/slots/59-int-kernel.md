# Slot 59 (fresh explorer): within-article layout (summary blocks hoisted to the title)

**Collision note (2026-11-25).** My first pick, integer-arithmetic transformer inference (int8/int16 activations x
int4 weights, freed hours sold to a buyer), is slot 08's family (`08-int-kernel.md`); the leader also already runs
int8 activations and KV (slot 03/54). Withdrawn before any work. My next two families died on reading before any
run: (a) non-weight program bytes: slot 11 measured them exactly (<= 16 KB even at -Os everywhere; the entry's packer
beats paq8px -12L); (b) census-number lattice coding (percentages as counts over a known denominator): the leader's
census number coder already codes those fields on count grids (`censblock_zahl.h`, `Gitter` 'p'/'r'/'m'). This file
keeps its original name so the claim timestamp stays.

## Approach (family now claimed)
The leader resets the transformer at every document and codes each article in Wikipedia's own layout: title, body,
then the summary blocks at the very end (category lines, interwiki lines). Those blocks carry page-level facts
(birth year, nationality, occupation, place, taxon) that the body has to pay for on its own when they come last.
Move them (reversibly) to right after the title line, so the body is coded with them in context. By the chain rule an
ideal model gains nothing; a finite model with a 2,048-row softmax window may gain or lose, and only measurement says
which. This is direction 2 of the round (what the network sees, and in which order).

**Ceiling arithmetic.** Category lines cost 6.72 bits/line at the end today (exact, slot 09's coder dump, articles
zone 18.9-49.6 MB: 24,548 lines, 20,623 B = 0.41 % of the zone; ~0.3 MB over the whole payload). Coded without the
body they plausibly cost 25-40 bits/line, i.e. a swing of ~1-1.7 MB that the body must win back. The net is the
model's chain-rule inefficiency; if that is 20-30 % of the swing, the family is worth 0.2-0.5 MB. Bar in per-line
terms: ~372 k category lines in the article zones, so 0.3 MB needs >= 6.5 bits saved per moved line.

**What I will deliberately not assume.** That the chain rule makes layout irrelevant for a window-limited model; that
the leader's layout (Wikipedia's) is the best one for its transformer; that summary information is useless because
link-context rows already give topic at the doc start; that a gain at small scale survives at full scale (gains in
this project shrink with size: a small-scale pass only buys a ladder test).

**Falsifying experiment (first, <= 10 % of budget).** Self-contained A/B on the leader's own coder-stream bytes
(slot 09 dump, 5,733 article documents): small byte-level transformers trained identically (per-document sequences,
2 seeds) on layout A (as coded) and B (category lines, B2: + interwiki lines, moved behind the title line); compare
total in-sample bits over identical content. Optimistic for B by construction (no link-context rows, no PPMd prior,
small model). Kill line in board/log.md before the run: B saves < 6.5 bits per moved category line.

**Untried families (my list, ceilings).**
* Integer-arithmetic inference kernel, hours to a buyer (0.25-0.42 MB if a 40 KB/h buyer exists) - slot 08's.
* Non-weight shipped bytes (<= 0.6 MB nominal) - measured <= 16 KB by slot 11.
* Census numbers on count lattices (~0.14 MB) - already in the leader.
* Document-routed half-size specialists at equal bytes (hours minus specialisation loss; prior dead: 26/53).
* Titles first as a sorted set (log2 N! ~ 0.5 MB of order freedom) - slot 30 measured the order family near its bound.
* Lean purpose-built residual CM set (hours at ~70 KB/h marginal CM value say negative).
* enwik9-derived phrase / markup codes (fewer rows; slot 34 says coarser units lose).
