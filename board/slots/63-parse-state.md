# Slot 63 (fresh explorer): exact wikitext parse state as zero-byte transformer inputs

**Claimed 2026-11-25** (second pick; first pick collided with slot 12, see 63-asym-derive.md).
Direction 2 of the owner's request: what the network sees versus what a deterministic parser sees.

## Approach
The transformer reads one byte row at a time and must infer the markup state of the page it is in: inside a link
target or its label, which template and which parameter, table row/column and the cell above, list/heading/ref/
URL/math/comment state, nesting depth. A causal parser over the coder stream computes this state exactly and for
free (the decoder has every earlier byte). Feed it as a small extra input embedding per row (zero-init, tens of
rows x 192 params, ~5 KB of S), retrain. Zero run time, near-zero bytes, so any gain is net.

Ceiling arithmetic: 0.3 MB of S needs 0.0064 bits/token at the transformer (0.47 MB per 0.01, measured exchange
rate). The family is worth it only if the transformer is measurably unsure of state that the parser knows; that is
the first thing to measure.

## What I deliberately do not assume
* that 12 KDA layers + 2,048-row attention already track the markup state (counting/alignment, e.g. the column of
  a table cell and the cell above it, is a known transformer weakness at small width);
* that slot 54's null result for CPU column contexts carries over to the network (the CPU bank and the network
  see different things);
* that a late (logit-level) probe bounds early fusion from above or below; it is only a screen.

## First falsifying measurement (kill line pre-registered in board/log.md)
Shipped weights, deployed numerics, the 300-document C40 slice used by slots 03/20/54. Per row: transformer
logits + final hidden state, and the parser state. Late-fusion screen: a state-conditioned correction on top of the
frozen transformer (per-state logit bias and a per-state low-rank adapter on the final hidden state), fitted on half
the documents, scored on the other half. Kill if the held-out gain is < 0.0015 bits/token (a quarter of the
0.0064 needed; early fusion would have to be > 4x the late screen). If alive: one ladder fine-tune with the
features vs the matched control, <= 5 GPU-h.

## Untried families (my list)
see 63-asym-derive.md (items 2, 4, 5, 6).

**Status 2026-11-25: KILLED.** Late-fusion screen on the A19 capture: features vs control -0.0013..-0.0017 bits/token
held out (kill line +0.0015); per-value bias +0.00003. Remaining list dead by earlier slots' measurements. See
docs/notes/63-parse-state.md.
