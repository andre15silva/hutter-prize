# Slot 65 (fresh explorer): structured lossless model of the int4 weight codes

Claimed 2026-11-25 by fresh explorer 65, before reading the other slots or the main line's notes.

## Approach
Question the number "today's int4 container costs 3.0 bits/weight". The container is paid twice, so every
0.1 bit/weight saved over ~10 M weights is ~0.25 MB of S. The idea: code the *same* int4 codes (no change to the
network, bit-exact) with a model that knows where the weights are wide and where they are narrow:
per-row, per-column and per-hidden-unit scale contexts (an MLP unit's up-projection row predicts its down-projection
column; a head's q/k/v rows predict each other), decoded adaptively so no side information is needed. If the codes
are heteroscedastic, a per-tensor symbol model wastes about (2s)^2 / (4 ln 2) bits/weight, where s is the spread
of log-std across rows x columns (s = 0.3 -> 0.13 b/w -> ~0.32 MB of S; s = 0.4 -> 0.23 b/w -> ~0.57 MB). Second
step, only if the first survives: put the same model into the QAT size term, so training is charged the real cost
and can make the structure stronger.

## What I deliberately do not assume
* that 3.0 bits/weight is the entropy floor of these codes, or that codes within a tensor are i.i.d.;
* that the QAT size term (a per-tensor symbol-entropy proxy, as far as I know) measures what the container pays;
* that "recoding the container: negative" (slot 03) or transform coding (slot 48) covered variance contexts:
  transforms remove linear correlation, not changing variance, and generic byte coders see the codes in one scan order;
* that "row scales lose after retraining" says anything about lossless coding (it changes the quantiser, this does not).

## Falsifying experiment (first, cheap, exact)
Decode the int4 codes of the shipped container (leader's and the current best QAT one), then compute exact
adaptive code lengths on the CPU: per-tensor static (reproduces the container), then adding row, column, row x
column and cross-matrix unit contexts (adaptive, no side info, plus a CM-style mix of them). Kill line, written to
board/log.md before running: if the best model saves < 0.12 bits/weight (< ~0.3 MB of S over both copies) against
the real container bytes, the family is dead.

## Untried families on my list (one line each, ceiling)
1. (claimed) structured lossless model of int4 codes: 0.25-0.6 MB.
2. Constructive once-paid fine bits (comp9 recomputes the LSB from coarse codes + enwik9, archive carries full codes):
   <= 1.2 MB, probably dead (data-driven LSB predictors are weak).
3. Integer (int8 x int4) transformer kernel to buy back hours of the 26.5 h, plus named buyers: 0.3-0.5 MB.
4. Slot 28's width optimum re-measured from scratch: <= 0.1 MB within the time limit (fails the bar on paper).
5. Coder pass-on (0.77) re-measured late in the stream and per token class: changes valuations, no own ceiling.
6. New classes of inserted context rows (same-template previous instance, table headers, section names): ~0.3 MB.
7. comp9-trained second model shipped once (comp9 runs the transformer batched): <= 0 by arithmetic.
8. Program bytes outside the container (~298 KB, paid twice): 0.1-0.3 MB.
9. Per-article choice among preprocessor variants chosen by the encoder: <= 0.25 MB.

## Status
* 2026-11-25T17:05Z killed by reading (slot 03 §1.2: shipped NP2 coder already uses row/column width-bucket contexts;
  per-row oracle 67 KB per copy).
* 2026-11-25T17:40Z killed by measurement (job 18481700): leave-one-out row x column scale contexts -15.9 KB per copy vs
  the shipped coder's static bucket entropy (kill line -140 KB). The rest of my list died on reading (taken by slots
  08/12/54/64/11, or below the bar by arithmetic). Slot closed. Write-up docs/notes/65-weight-code-contexts.md.
