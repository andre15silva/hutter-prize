# Slot 95 (fresh explorer, round 6: redesign ≥ 0.5 MB): encoder-side fitting — collided with slot 12, killed

No code, no CPU or GPU jobs. Everything below is arithmetic on numbers already measured in slots 05, 12 and 28.
Round-6 peers took two other picks from my list before I could claim them: 93 (ship a training set, not weights)
and 94 (ship a posterior by relative-entropy coding).

## The idea
Weights count twice only because comp9 must hold everything archive9 holds. Anything comp9 can compute from enwik9
inside its own time limit is paid for once. So: comp9 ships a smaller seed W_s, trains it on enwik9 into a full-size
W' in the encoder's spare hours (it has the whole text, in any order), and writes W' into archive9. The decoder
does not change. S − S0 = −(C* − C_s) + (1 − r)·ΔD, where ΔD is the seed's payload penalty and r is the share of it
that the encoder's training recovers.

**Collision.** This is slot 12's tier 3, including the enabler (teacher-forced batching in comp9, which slot 08 measured
at ×0.76, ≈ 6 h). Slots 21, 26, 30, 63 and 76 picked it too and withdrew. Slot 12 measured it with post-hoc (PTQ-like)
seeds: at most 52 % recovered at 30 M rows, where 89 % was needed.

## The one part 12 did not cover: seeds on the size line
12's seeds were post-hoc edits of the shipped weights. Their damage is about 7× the container bytes they save, so they
needed about 90 % recovery. A seed that is itself a converged smaller model (slot 28's retrained prune arms) has a
much lower break-even. Container sizes are scaled from 3,469,278 B by parameter count; ΔD = ΔS(28) + 2 × bytes saved.

| seed (slot 28 arm) | params | saved per copy | ΔS at full scale (28) | ΔD | break-even r | r for −0.5 MB |
|---|---:|---:|---:|---:|---:|---:|
| p768 | 7.71 M | 0.59 MB | +0.08 … +0.64 MB | 1.26 … 1.82 MB | 0.53 … 0.68 | 0.93 … 0.95 |
| p512 | 6.14 M | 1.18 MB | +0.27 … +1.51 MB | 2.62 … 3.86 MB | 0.55 … 0.70 | 0.74 … 0.82 |

(The ΔS ranges are 28's own: pre-registered e4 numbers, and their projection to e16.)

**What the encoder can actually do.** Its budget is 15–30 M rows of one-core training (12: 5.3 h spare + 6 h from
batching, 1.5–2.8 M rows/h). That is 3–5 % of an epoch. To turn the seed into the full-size W', the encoder has to
grow new units and train them. Slot 05 measured how fast grown units start to pay
(`docs/notes/05-transformer-exchange-rate.md` §2.4–2.5, C40 pilots):
* A widened arm is **worse** than its unwidened control for the first C40 epochs: +0.0009 at epoch 1, +0.0086 at
  epoch 2, +0.0068 at epoch 4. It crosses the control only after 200–260 optimizer steps, between C40 epochs 4 and 8
  (+0.0068 → −0.0091), i.e. after roughly 100–190 M rows.
* Growth's gain keeps building to the end of a 60-epoch plan: 36 % at epoch 16 and 74 % at epoch 32. A late graft
  gets 23 % of the from-start effect after 30 more epochs.

The encoder's 15–30 M rows are about 0.6–1.25 C40 epochs. So **r ≤ 0** for every seed size, against the 0.74–0.95
that the 0.5 MB bar needs. At r = 0 the family costs +0.67…+1.23 MB (p768 seed) and +1.44…+2.68 MB (p512 seed). A low-LR CPU
fine-tune avoids the early noise penalty, but it then learns more slowly still: 12's own LR ×0.05 arms recovered
29–35 %, against 52 % at LR ×0.20. Closed, and by a wide margin.

## The other families on my list (written before reading the main line)
| family | ceiling | verdict |
|---|---|---|
| A. encoder-side fitting (this note) | ≤ 1.2 MB at r = 1 | slot 12's family; on-line seeds dead (r ≤ 0 at the CPU budget) |
| B. relative-entropy (MIRACLE) coding of weights | ≤ 0.55–0.59 MB before retraining | slot 94's (lower slot). Block overhead log2(I+1)+c bits per block of I bits: for a searchable I ≤ 24, that is ≥ 0.7 bits/weight, against a ≤ 0.254 bit/weight gain |
| C. semi-static, encoder-derived count tables shipped once | ≈ 0 | a semi-static table costs about what an adaptive model pays to learn it (Rissanen), and PPMd and the CM bank are already adaptive; also slot 12 tier 1 and slot 63's list |
| D. ship a training set, decoder trains | negative by MBs | slot 93's (lower slot); the CPU has ≈ 1e16 FLOP against ≈ 3e18 used in training |
| E. move memorisation to first-occurrence material | ≤ 14 KB | slot 67 measured it: only 0.6–0.8 % of the in-sample advantage sits on rows PPMd already predicts |
| F. bits-back over tokenisation ambiguity (code vs spelled form) | ≪ 0.3 MB | slot 11: about 3 KB of non-canonical mass; slot 55: spelled forms cost 5–6 % more |
| G. encoder-side extra training of a same-size model | ≈ 0 | 30 M rows of CPU against ~500 epochs; slot 68 prices a GPU doubling at ≈ 0.2 MB |
| H. snapshot / delta-coded second weight set as an ensemble partner | ≤ 0.53 MB (53's −0.85 % for an *independent* partner) | dead on time: a second full pass costs +26 h with ≤ 5 h of headroom; snapshot deltas carry little diversity |
| I. encoder-trained small partner shipped once | ≤ 0.1–0.2 MB | a 1 M-parameter model at < 0.5 epoch is far weaker than the CM bank (slots 12, 26, 53) |
| J. zero-byte spelling features for dictionary-code rows | ≤ 0.1 MB | near 27 and 86: whole-word codes beat compositional pieces |

## What this says about the theme
Every route to a cheaper byte of weights is now closed:
* coding a byte of weights differently: 23, 35, 48, 65, 94;
* paying for it once instead of twice: 12, 77, 93, this note, and the rules (76);
* replacing it with run time: 07, 12, 25, 53, 56, 58, 69;
* making it hold more per byte through precision or structure: 46, 51, 60, 66, 89–91.

The one lever with a ≥ 1 MB ceiling, ship-once, fails on one number: how much information one CPU core can put into
weights in about 11 h. 12 and 05 measured it, and it is far below what is needed, whether the seed is damaged
(≤ 52 % recovered) or simply smaller (r ≤ 0). A future redesign that claims to move the bytes line should first say
which of these four routes it takes, and why the measurement that closed that route does not apply to it.

## What I would try next
Nothing in this family. The only number that could reopen it is a CPU trainer an order of magnitude faster per row
(≥ 150 M rows in ~11 h on one AVX2 core, i.e. ~14 M rows/h, close to the C++ engine's *inference* rate of 18.7 M rows/h).
That is not realistic for a training step that costs about 3× a forward pass.
