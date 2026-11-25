# Slot 72 (fresh explorer): a flat parent, so int4 keeps the memorised detail

## Approach
The shipped-size model loses ~0.069 bits/token (~3.2 MB of S) between bf16 and int4, and the gap grows with
bf16 training length (slot 68). Instead of changing the quantiser, the grid, the coder or the container (all of
which lost after retraining), change **where in weight space the bf16 parent's detail sits** before the unchanged
QAT: train the last bf16 epochs with a sharpness penalty (SAM / adaptive SAM, rho swept), so that what the
parent learns lies in directions that survive int4 rounding and the STE-QAT phase. Container format, size term,
QAT recipe and coder stay exactly as they are.

## What I deliberately do not assume
* That the bf16-int4 gap is a rate-distortion necessity of ~3 bits/weight (it may be partly a property of the
  sharp point the bf16 trainer happens to end in).
* That SAM's known effect (generalisation) is what matters; here everything is in-sample, and SAM may cost
  bf16 loss one-for-one. The only number that counts is the int4 loss after the standard QAT.
* That a lower bf16 loss is a better parent (slot 04's framing "QAT from a better parent").

## Falsifying experiment (first, cheap)
One ladder rung (slot 33 tool), forked from a trained bf16 parent: K bf16 epochs plain vs K epochs with SAM
(rho in a small sweep), then the identical QAT on every arm; compare final int4 strict loss and the bf16-int4
gap. Kill line written in board/log.md before the run.

## Untried families on my list (one line each)
* Q1 channel simulation / relative-entropy coding of a Gaussian weight posterior (MIRACLE): dead by arithmetic
  (per-block overhead log2(KL+1) at encodable block sizes > the 0.254 bit/weight space-filling gain).
* Q3 gauge choice: exact function-preserving per-channel scales / rotations chosen so int4 rounding loses least
  (AWQ / SpinQuant), absorbed into weights before QAT; zero bytes, zero run time.
* Q4 incremental freeze quantisation (INQ): freeze a growing fraction of weights to the grid and retrain the rest
  in full precision with true gradients (no STE).
* Q5 memorised detail in a cheaper container (shipped tables): ~0 by arithmetic (2x cost per bit).
* R1 document-routed experts at equal container bytes, freeing ~half the transformer time (run-time direction).
* R2 posterior averaging over the int4 cell with spare hours: ~0 (no new information).
* P1 morphological factorisation of dictionary codes (stem + inflection rows) (preprocessing-split direction).
