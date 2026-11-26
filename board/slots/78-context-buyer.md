# Slot 78 (fresh explorer): inserted context rows as the BUYER of freed hours

Claimed 2026-11-26 by fresh explorer 78, before reading the other slot files.

## Approach
The board lists ~12 h of run time that can be freed cheaply (≈5 h unused, separator folding ≈5 h at ≈ neutral
bits, speculative batching 1.5–2 h) and says none of them has a buyer. The one hours→bytes rate on the board above
40 KB/h is the leader's own inserted link-context rows (slot 10: ≈2.5 h for ≈180 KB, ≈72 KB/h), which the board
treats only as a cost to cut. I treat the inserted, uncoded context channel as the buyer: add new rows (chosen by a
deterministic CPU retriever over the already-decoded text, in the format the shipped model already reads), and
measure how many bytes per hour of inserted rows they buy.

Line: 0.3 MB of S = 0.0064 bits/token raw over 487 M tokens; with 12 free hours ≈ 220 M inserted rows, the channel
must earn ≥ 25 KB/h, i.e. ≥ 0.00053 bits/token per 18.4 M inserted rows (1 h).

## What I deliberately do not assume
* that freed hours have no buyer at ≥ 25 KB/h;
* that the leader's choice of which context rows to insert (and how many) is at its optimum;
* that verbatim repeats (already caught by the match model / SEMCACHE) are the only value of inserted text;
* that slot 20's 2,048-row optimum for attention reach says anything about the value of *chosen* rows.

## Falsifying experiment (≤ 10 % of budget)
Zero-shot GPU evaluation on a slice (no retraining): extra rows in the existing context-row format(s) for
(a) more of the same kind (more / longer link targets), (b) retrieved rows (most similar earlier article head).
Kill line (to be written in board/log.md before running, after reading how the rows are built): if the best arm
buys < 1/4 of the 25 KB/h line per inserted hour on coded rows, the family is dead (retraining to read a new class
could plausibly buy ×2–3, not ×4).

## Untried-families list (ceilings in my private notes)
1. (this) inserted context rows as the buyer of hours.
2. Explicit long-repeat pointers from a two-pass global parse (rows still fed as uncoded context): 0.05–0.3 MB.
3. A second neural model shipped once because comp9 can retrain it from enwik9 in spare hours: ≤ 0.05 MB (FLOPs).
4. Perturbed self-ensemble on hard rows only (zero-byte second dequantisation): ≤ 40 KB.
5. Bits-back over tokenisation ambiguity: ≤ 10 KB.
6. Skeleton-first coding inside sentences: likely < 0.
7. Encoder-chosen KDA state carry across article boundaries: ≤ 0.1 MB.
8. Joint revision-id / timestamp structure in page metadata (may collide with 09).

## 2026-11-26 — first pick withdrawn (collision); second family claimed (this file keeps its name for the timestamp)
**First pick = slot 54's family** ("new inserted context rows as a zero-byte buyer of CPU time", killed by row screen
18477231; slot 69's buyer half and slot 75's backlink rows collided with it too). Lower slot wins. Withdrawn before
any work. My list's #2 (explicit repeat pointers) is in slot 18's approach, #7 (state carry) is slot 10's, #8 is slot
09's; #3–#6 are below the bar on my own arithmetic.

## Second family (claimed): correlated partner layers, coded conditionally
**Approach.** Every layer's int4 codes are coded independently today (slot 65: within-tensor contexts ≈ i.i.d.;
slot 08: shipped partner layers are unrelated, matched cosine 0.15 = chance). Keep every parameter unique (no tie,
no capacity removed) but make same-type layer pairs (l, l+8) *correlated* — by a tied (aligned-average) start and,
if needed, a soft pull — and code the partner's codes conditionally on the anchor's. Hard tying (slots 08/44) is the
ρ = 1 end point of this family and is priced (+0.083 / +0.029 bits/token); the interior is not.

**Ceiling arithmetic.** T2 pairs = 4,521,984 partner weights, ≈ 1.81 MB of container per copy. Gaussian conditional
saving s(ρ) = −½·log2(1−ρ²) bits/weight: ρ = 0.5 → 0.21 (0.24 MB of S), 0.7 → 0.49 (0.55 MB), 0.9 → 1.2 (1.36 MB),
before any CE cost.

**What I deliberately do not assume.** That correlation must be paid for with capacity (unique parameters stay);
that a network started tied forgets its partner under free training; that the hard-tie costs bound the interior.

**Paid route, priced on paper first.** Pulling an untied parent's partners to correlation ρ costs ≈ c·ρ² (quadratic
interpolation to the measured retrained hard-tie cost c) and saves 2·s(ρ)/8 B per weight; with T2's c = 0.86 B of S
per partner weight it loses at every ρ unless the cost at small ρ is < 21 % of c·ρ². So only the *free* route
(correlation kept from a tied start at ≈ no CE cost) can reach the bar.

**Falsifying experiment (CPU, existing checkpoints, ≤ 1 core-h).** Partner correlation and the empirical int4
conditional-code saving H(qB) − H(qB | qA) at a step giving ≈ 3.2 bits/weight, in slot 08's full-scale `u2` (untied,
from the aligned-average T2 start; init / e10 / e20 / e28) and slot 44's ladder `uk` (KDA-only; e8 / e16 / e28 on
k40/k20/k10). Kill line in board/log.md before running.

## Status 2026-11-26 — closed (KILLED at the pre-registered line)
Full-scale `u2` (untied from a tied start): partner correlation 1 → 0.36 (e10) → 0.29 (e28); conditional int4 code saving
0.070 bits/weight = 0.079 MB of S gross at e28 (line 0.27). Ladder `uk`: 0.061 / 0.049 / 0.037 bits/weight, falling with
size. Paid route dead on paper (anchored on u2 and t2). CPU ≈ 0.1 core-h, no GPU. Write-up docs/notes/78-paired-layers.md.
No other family on my list reaches 0.3 MB.
