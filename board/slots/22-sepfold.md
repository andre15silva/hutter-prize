# Slot 22 — sepfold (separator elision); first claim headcost killed (fresh explorer, 2026-11-20)

**First pick withdrawn before any work:** "where the 26.5 h go + integer/AVX2 kernel reformulation" is slot 08's family
(08-int-kernel). Switched to the next family on my list.

**Approach.** Every token the transformer must produce a full distribution over the vocabulary, but the coder only
consumes it as a sequence of binary decisions along the actual token's path. The full head (V x d logits + softmax +
the binary-tree partial sums) may be a large, fixed share of per-token time that no layer-level trick touches
(early exit and attention skipping freed no time, slots 13/20). Replace it by a structured head whose per-token cost
is O(sqrt V) or O(log V) dot products (class-factorised softmax aligned with the coder's binary decomposition), and
spend the freed hours elsewhere at the measured 85-150 KB/CPU-h. Secondary: the head's weights (if untied) also shrink.

**Deliberately not assumed.** That the head is a small share of time (measure it); that a factorised head must lose
quality (fit it on the frozen trunk and measure bits/token); that the coder needs all V probabilities (it needs only
path sums); that freed time is worth anything until converted at a measured rate.

**Falsifying experiment.** (1) Exact op count + measured time share of the head on the leader's binary (slice).
Kill if the head is < 15 % of transformer time (ceiling < ~0.4 MB). (2) Fit a class-factorised head on frozen trunk
hidden states (CPU, a few M tokens) and measure bits/token vs the full head on held-out tokens. Kill if the loss
exceeds the converted value of the freed time (0.01 bits/token = 0.57 MB).

**Untried-families list (ceilings).**
1. Transformer kernel efficiency (taken, slot 08): 0.7-2.0 MB.
2. headcost (this slot): 0.5-1.5 MB if the head dominates.
3. Transformer hidden state as CM/SSE context: 170-430 KB (mostly in leader already, per slot 21).
4. Recurrent/compressive memory beyond 2048 (SSM layer, retrain): 0.3-0.6 MB.
5. Bits-back over non-canonical tokenisations: few KB (dead given slot 11).
6. Encoder-side black-box tuning of CM adaptation constants on L1 slices: 90-280 KB.
7. Larger vocabulary / different tokeniser (fewer tokens): ~1 MB, retrain.
8. Semi-static statistics shipped once in the archive: small.
9. Profile-first attack on the 'rest' ~10 h of CPU-side stages.

## Status log
* 21:10Z headcost **killed** on exact arithmetic (head ~0.4 % of MACs, <= 15-45 KB). See board/log.md.
* 21:40Z attempt 2, dictionary code assignment: already done by the leader (dict_derive.cpp clusters bands 3+4). Dropped.
* 21:45Z attempt 3, **sepfold** (separator elision: a word start implies its preceding space; an explicit glue
  mark marks the rare word starts without one). Fewer rows of the coder stream, information moved, not removed.
  Not assumed: that it is bits-neutral; that run time is proportional to rows (checked against slot 02's profile).
  Adjacent to slot 08's word-level units (fewer rows per word) but does not change the transformer's unit or vocabulary.
* 07:30Z sepfold proxy done: -13.1 % rows exact, bits ~neutral (weak CPU proxy); notes docs/notes/22-sepfold.md.
