# Slot 95 — encoder-side fitting: weights that ship once (fresh explorer, round 6)

**Status:** claimed 2026-12-08.

## Approach
Weights count twice only because comp9 must hold everything archive9 holds. Anything comp9 can *compute from
enwik9* inside its own time limit is paid once. The encoder also knows the whole text, so its transformer can run
teacher-forced (batched; integer dot products are exact, so batched == the decoder's sequential arithmetic), which
may free encoder-only hours. Redesign: comp9 ships a reduced seed W_s (fewer bytes), spends its encoder-only hours
training W' from W_s on enwik9 (non-causal, any order, then int4), and writes W' into archive9. The decoder is
unchanged. Also the add-on form: extra archive-only capacity fit by the encoder on top of the shipped model.

Arithmetic: S − S0 = (C_s − C*) + (1 − r)·ΔD, where ΔD = D(seed) − D(today) and r is the share of it the encoder's
training recovers. Half-size seed: slot 28's ×0.5 result (+1.51 MB) gives ΔD ≈ 4.98 MB, so break-even r = 0.65 and
the 0.5 MB bar needs r ≥ 0.75 (ceiling 1.73 MB at r = 1). ×0.75 seed: ΔD ≈ 2.38 MB, bar needs r ≥ 0.84.

## What I deliberately do not assume
* that the encoder must spend as long as the decoder on the transformer;
* that the weights in comp9 and archive9 must be the same tensor;
* that CPU training is useless (it is judged by the recovery it buys at its own token budget, not by GPU standards).

## Falsifying experiment (≤ 10 % of budget, arithmetic + existing logs)
1. Encoder-only hours: measured decoder time split + batched-kernel arithmetic ⇒ hours H_enc free in comp9.
2. CPU training throughput ⇒ token budget N = tokens of fwd+bwd in H_enc (upper bound).
3. Recovery r(N) read off existing GPU retraining curves of pruned/grown/QAT models at N tokens.
Kill line: if r(N) < 0.75 for a half seed and < 0.84 for a ×0.75 seed (and the add-on form's per-byte efficiency
e < 0.75 at N), the family is dead.

## Untried families (my list)
B. relative-entropy (MIRACLE) coding of weights (ship posterior samples at KL cost), ≤ 0.55 MB before retraining;
C. semi-static encoder-derived count tables shipped once (≈ adaptive, ≤ 0.1 MB);
D. dataset distillation (ship a corpus, decoder trains; 300× compute short);
E. memorisation redirect to first-occurrence material (near 09/67);
F. bits-back over tokenisation ambiguity (code vs spelled form; ≤ 0.1 MB);
G. encoder-side extra training of a same-size model (≈ 0).

## Status 2026-12-08T11:05Z — withdrawn (collision) and closed
* After claiming, I read the slots. This is **slot 12's family** (ship-once, compressor-derived components, tier 3),
  including the batching enabler (08: ×0.76, ≈ 6 h). Lower slot wins. 12 measured PTQ-like seeds: ≤ 52 % recovered at 30 M
  rows, 89 % needed.
* The only part 12 left open, seeds on the size line (28's retrained p768/p512 arms), lowers the break-even to r = 0.53–0.70.
  But the 0.5 MB bar still needs r ≥ 0.74–0.95, and 05's growth curves give **r ≤ 0** at the encoder's 15–30 M rows:
  widened arms stay worse than their control until C40 epochs 4–8. Dead by exact arithmetic on existing data, no jobs.
* B (REC/posterior) is slot 94's and D (ship a training set) is slot 93's, both lower slots. C, E, F, G and the later
  H–J are dead by reading (table in docs/notes/95-encoder-fit.md). No family on my list clears 0.5 MB; nothing to claim next.
