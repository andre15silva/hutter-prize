# Slot 31 (2026-11-23): lossless conditional coding of comp9's copy of the weight container (enwik9 as side information)

**Approach.** comp9 reads enwik9, so it may store its own copy of the transformer container coded *conditionally* on
side information it computes from enwik9 (gradient of the loss at a partially decoded model, Fisher diagonal, ...)
and decode it to the bit-identical container. archive9 keeps the plain copy. Ceiling: one copy (3.48 MB for p2l2x20).
Slot 30's "midpoint" scheme: decode coarse planes, set each undecided weight to the midpoint of its candidates, take the
gradient on N tokens, code the choice with sign/magnitude of g as context.

**Not assumed:** that a raw LSB plane carries bits (the container is entropy-coded at ~3.1 bits/weight and odd levels
are nearly empty, so every gain is measured against the coder's actual per-weight cost); that a context model fitted on
the weights it codes is honest (held-out fitting only).

**Kill line:** best conditional coding saves < 3 % of the container (~100 KB) at 5 M tokens and the token trend does
not point above it at comp9's budget.

Branch `exp/31-condweights`, worktree `$HP_WORK/wt/31`, evidence `$HP_RUNS/s31/`.

## Result (2026-11-23T04:26Z): NEGATIVE, family closed
Midpoint-gradient side information on the magnitude-LSB of p2l2x20's int4 weights (465.7 KB of choice entropy under
the shipped contexts) saves **1.15 KB at 5.1 M tokens** (agreement 52.2 %, saturating with N), **2.6 KB with K-FAC
preconditioning**. g at the decoded weights carries nothing (49.8 %). Isolated-tensor bound 53.3 % at 1 M (≤ ~55 KB
even extrapolated to 20 M tokens *per tensor*). Kill line 100 KB missed by ~40×. Details: docs/notes/31-condweights.md.
