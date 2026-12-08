# Slot 93 (fresh explorer, round 6: redesigns >= 0.5 MB) — weights as the output of a CPU training run

**Claimed 2026-12-08.** Order note: before writing this file I read only the prompt, `docs/rules.md`,
`docs/protocol.md`, the slot *file names*, and (to check a rules idea of mine) slots 76/77 and the litreview's
deep-thin line. My first pick, "weights counted once via the rules' single-program clause", is killed by slot 76's
reading of hrules (comp9a = decomp9 is still counted 2x); my second (comp9-computable parameters shipped once) is
76's "comp9 regenerates weights by CPU training" and slot 12's. This file is my third pick.

## Approach
Change *what is shipped*: instead of 3.47 MB of int4 codes (6.94 MB of S), ship a small object from which both
programs compute the weights on the judge's CPU before coding: a distilled synthetic training set (dataset
distillation / "teaching set") plus a seed, optionally a coarse low-byte initial model. Both comp9 and the
decompressor run the same deterministic fp32 training (bit-exact on one machine, one thread). The weights then cost
the distilled set's bytes, not the container, and carry no int4 rounding loss (no container to round for).

**Ceiling.** Up to 6.94 MB of S minus the distilled set (counted twice) minus the quality loss of the CPU-trained
model. Break-even: the CPU-trained model may be at most 6.9 MB / (0.73 x 487.3 M / 8 B) ~ 0.155 bits/token worse
than the shipped 1.40901 (0.226 at s = 0.5), *and* its training must fit in the hours left after inference.

## What I deliberately do not assume
* That weights must be shipped as weights (the decoder may be any deterministic computation, including SGD).
* That dataset distillation results on images say anything about a 37k-tokens/param in-sample LM; only this
  model's own learning curve and the CPU's FLOPs decide.
* That the int4 gap must be paid (a CPU-trained model is never rounded).

## Falsifying experiment (first, minutes, exact arithmetic on existing logs)
1. CPU training budget: hours left in the 54.5 h limit after transformer inference (26.5 h) and the CM stack
   (or dropping the CM stack, which then costs its own contribution), at the measured inference rate, converted to
   token-passes of training (fwd+bwd ~ 3x fwd).
2. From the real training logs (`$HP_WORK/runs/*/train/log.jsonl`), the from-scratch loss of this architecture at
   that many token-passes, and at 10x and 100x that many (a distilled set would have to make SGD 10-100x more
   sample-efficient than real data, which no LM distillation result does).
**Kill line:** if, even granting a 100x sample-efficiency multiplier from distillation, the from-scratch loss at the
CPU budget is > 1.409 + 0.155 bits/token, the family is dead.

## Untried families (my list, written before reading the board; ceilings)
1. Rules route to counting the weights once (3.47 MB) — dead by reading (slot 76).
2. comp9-computable parameter blocks shipped once in the archive (<= bytes of block; needs >= 14 % of the container
   fitted in comp9's ~5 spare hours) — slot 12/76's.
3. (this) weights = output of a CPU training run on a shipped distilled set (<= 6.9 MB).
4. Shape at fixed bytes: depth <-> width and MLP <-> mixer byte split (MobileLLM-size effects 1-2 % ~ 0.6-1.3 MB on
   paper; slot 71's paper check says < 0.1 MB). Falsifier: per-byte marginal values from slots 28/38/64/75.
5. Hours -> bytes ledger: free ~12-20 h and buy at <= 40 KB/h (<= 0.5-0.8 MB, diminishing). Falsifier: arithmetic.
6. Specialist models at equal total bytes, encoder-routed per document (dead by reasoning; 26/53).
7. Compressed long context / gist rows extending reach (<= 0.27 MB by slot 61).
8. Meta-learned online learner with cross-document memory (07/12/47/55 neighbourhood).

## Status 2026-12-08T11:00Z: closed, dead by arithmetic on the real learning curve
Beehive's from-scratch log of this architecture: the 0.5 MB target needs ~2–5 cooled epochs of full-size SGD (3.4–17×
the ≤ 28 h a one-core decoder has, even dropping the CM stack). The pre-registered 100×-compute line is therefore *not*
met by compute alone. The family dies on data: a ≤ 1.5 MB teaching set would need ≥ 300× compression of ≥ 593 M rows at
near-full quality. The online form costs +29.2 MB (prequential 1.853 vs 1.2697 bits/row). See
`docs/notes/93-trained-not-shipped.md`. The rest of my list is below the bar by reading.
