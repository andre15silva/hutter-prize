# Slot 63 (fresh explorer): asymmetric compressor, weights derived inside comp9 ship once

**Claimed 2026-11-25.**

## Approach
S = |comp9| + |archive9|, and the transformer weights are in both. But comp9 has enwik9 as input and its own
time limit, and the decoder never needs to reproduce what comp9 computes: it reads it from archive9. So any
block of weights that comp9 can *derive from enwik9* (plus the rest of the shipped weights) inside its own run
time ships **once** instead of twice. Candidate block: the last layer(s) of the transformer (MLP, head), refit
by comp9 on enwik9 with the trunk frozen. Possible time source for comp9 only: the encoder knows every token,
so its transformer pass can be teacher-forced and batched (matrix-matrix) instead of row by row.

Ceiling arithmetic: a block that is a share f of the 3.74 MB container and is refit at equal quality saves
f x 3.74 MB of S (its comp9 copy): f = 10 % -> 0.37 MB, 20 % -> 0.75 MB. Alternatively ship the refit block at
twice the precision for the same S and recover its share of the int4 rounding loss.

## What I deliberately do not assume
* that comp9 and the decompressor must hold the same weights, or run the same amount of work;
* that comp9's run time is fixed at the decoder's (the encoder sees the future and can batch);
* that a CPU refit must reproduce the GPU-trained weights (slot 31 tried lossless prediction of them; here
  the refit weights *replace* them).

## First falsifying measurement (pre-registered in board/log.md before running)
Trained parent, trunk frozen, the last block re-initialised and refit under a CPU-realistic budget
(tokens x FLOPs that one core does in the hours comp9 can spare). Kill if the bits/token loss (in S, at
0.47 MB per 0.01 bits/token) exceeds the bytes the block saves.

## Untried families (my list, ceilings)
1. (this) asymmetric derivation in comp9: 0.3-0.75 MB.
2. small raw-byte neural model mixed in, paid by freed hours: <= 0.3 MB net.
3. deterministic parse-state features (inside link/template/table) as extra network inputs: 0.1-0.3 MB.
4. per-article latent with bits-back refund, network conditioned on it: <= 0.25 MB + conditioning gain.
5. semi-static big n-gram/phrase model computed by comp9, shipped once: ~0 by MDL.
6. bits-back over alternative segmentations of the dictionary stream: 0.4-0.8 MB in theory, decode time infeasible.
