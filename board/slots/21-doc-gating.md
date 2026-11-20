# Slot 21 — doc-gating: the encoder decides, per document, which costly components the decoder runs (fresh explorer, 2026-11-20)

**First pick withdrawn before any work:** "comp9 derives the weights from enwik9 so they ship once" is slot 12's
family (tier 3, measured negative: one-core fine-tune recovers <= 52 % of the damage). Switched to the next family on
my list with the best ceiling-to-cost ratio that no slot owns.

## Approach
Every costly CPU component (fxcm text model 12.2 h in text, fast-weight head 3.0 h, SEMCACHE 1.4 h, BITLSTM 0.9 h)
runs on every document. Its value per CPU-second is very likely not uniform over documents (lists, tables, stubs,
prose, near-duplicates). The compressor knows each document before coding it, so it can decide, per document (or per
document segment), which components the decoder runs, and send the decision as a few bits of side information. The
decoder skips the component there (no predict, no update) and the freed decoder hours are re-spent where the margin
is highest. Gain = sum over gated documents of (marginal rate - document's own rate) x time - side info - lost learning.

## What I deliberately do not assume
* that a component's value is proportional to the bytes it sees (measure per-document heterogeneity first);
* that the gate must be a rule the decoder computes (the encoder may decide with information the decoder lacks);
* that skipping a component's updates on a document is free for later documents (lost learning is measured);
* that the existing 50-KB-window ablations show the per-document picture (they average ~20 documents).

## Falsifying experiment
1. Exact per-document value of fxcm in article text from the existing per-bit dumps (control vs fxcm-neutral,
   job 18378601, 30.7 MB of articles): gating curve "fraction of fxcm time removed vs fraction of its bytes lost".
   Kill if removing the lowest-value 30 % of its time loses > 20 % of its value (no better than ~1.5x uniform).
2. If alive: an L1 build with a real per-document skip (no predict, no update) driven by an oracle/heuristic gate
   list, against the control, to measure lost learning and instruction savings.

## Untried families (my list)
* integer-activation transformer kernels (taken: 08); hidden-state CM contexts (mostly in leader: SEMCACHE/BITLSTM)
* lossless conditional coding of comp9's weight copy given enwik9 gradients (12-adjacent; not pursued)
* test-machine microarchitecture arbitrage (limit is 70000/GB5; rules risk, judge picks the machine)
* fewer, longer tokens (needs retraining); non-causal coding order (needs retraining); bits-back over tokenisation (dead)
* page ids / metadata coded after the article content they describe (content-conditioned metadata)
