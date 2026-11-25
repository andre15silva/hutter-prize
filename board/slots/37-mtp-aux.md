# Slot 37 — zero-byte auxiliary future-prediction objectives (multi-token prediction) (fresh explorer)

## Approach
Train the transformer with extra heads that predict token t+2 (and further) from the state at t, used only as an
auxiliary loss and dropped before shipping: 0 bytes in S, 0 run time in the coder. Two forms: (a) independent
linear head on the final state (Gloeckle et al. 2024), (b) DeepSeek-V3-style sequential module that also sees the
embedding of token t+1. The question is whether the denser supervision buys next-token cross-entropy *in-sample*
(the coder's metric) at equal parameters, and whether the gain survives long training (deep memorisation regime).

## What I deliberately do not assume
* that MTP only pays at large scale (that result is for held-out benchmarks; our metric is in-sample next-byte CE,
  and byte-level models were the case where MTP helped most);
* that an auxiliary loss must compete for capacity (it may act as a curriculum that is annealed away);
* that a CPU-proxy gain transfers: the decisive check is whether the gain grows or shrinks with epochs.

## Falsifying experiment
Slot 32's CPU replica (729 k params, real coder stream + real PPMd prior, in-sample score), paired seeds, 8 epochs:
base vs MTP-linear vs MTP-sequential (aux weight 0.3). Kill if no arm beats its paired base by > 0.3 % at 8 epochs,
or if the gain shrinks by more than half from 8 to 16 epochs (the real model has had ~700 epochs).

## Untried families (list written before reading the main line; first pick withdrawn, see 37-cold-start.md)
* Cold-start priors for the coder's online learners — taken by slot 11 (G), weak negative.
* Meta-learned test-time adaptation — dead by slot 07's fact (in-sample model, no drift to follow).
* Same-weights test-time views (ensembles of input perturbations) — dead by arithmetic: KDA needs a full 26.5 h pass.
* Numeric-value expert — digits are 3.5 % of bits at 1.43 bits/byte; ceiling ≲ 0.1 MB.
* Offline-learned word classes as CM contexts — ≤ 40 KB by slot 17's screens.
* Any-order / skeleton-first coding — ~0 by the chain rule for a good causal model.
* Absolute file position as a free input — dead by slot 17's fact (docs identified from their first rows).
