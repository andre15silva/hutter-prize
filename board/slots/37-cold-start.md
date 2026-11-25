# Slot 37 — cold-start priors for the coder's online learners (fresh explorer)

## Approach
Every run of the coder starts its online learners (mixer weights, APM/SSE tables, StateMap/SSCM
counters, the BITLSTM, adaptive learning-rate state, hashed context tables) from a generic
initial state. The question is not *how fast* they learn (rates: slot 36) or *what architecture*
they have (slot 11), but *what they know at byte 0*. An offline-learned initial state (shipped,
so paid 2x) could remove part of the warm-up loss.

Ceiling = warm-up gap: cost(prefix | cold start) − cost(prefix | learners pre-warmed on a disjoint
slice of enwik9). Only the part carried by small, shippable state (mixers/APM/SSE/LSTM, not the
GB-sized hashed tables) is reachable, minus its 2x byte price.

## What I deliberately do not assume
* that warm-up is negligible because the transformer is already pretrained (the mixers, SSE and LSTM
  still start blind on how to weight it);
* that warm-up cost is front-loaded only in the first MB (decaying learning rates can freeze a poor
  early state for a long time);
* that the existing init was chosen with the transformer present.

## Falsifying experiment
Two L1 partial coder runs on the same prefix P of the coder stream: (1) cold, as shipped; (2) the coder
first processes a disjoint slice W of enwik9 (warm-up, bits discarded), then codes P. If
cost(P|cold) − cost(P|warm) < ~100 KB integrated over the file, the family is dead. If larger,
split it: transfer only the small learners' state from (2) into a cold run.

## Untried families (my list, written before reading the main line)
* Meta-learned test-time adaptation (shipped weights trained so a cheap online adapter update works).
* Precision–width frontier at fixed bytes and time with LUT kernels whose cost scales with bit width.
* Numeric-value expert (digit strings modelled by value distributions, table columns).
* Multi-token-prediction auxiliary loss in training (0 shipped bytes).
* Offline-learned word classes as CM contexts.
* Any-order / skeleton-first coding with two-sided context.
* Free side information: absolute file position as a learned input (decoder knows it for free).

## 2026-11-24 — withdrawn after reading the slots (collision)
Slot 11 listed this exact family as its item G ("semi-static global priors: ship an offline-learned initial state
for CMs/mixers") and logged a weak negative (gain over the transformer flat from 15 to 49.6 MB of slot 09's dump).
Lower slot wins: slot 37 moves to `board/slots/37-mtp-aux.md`.
