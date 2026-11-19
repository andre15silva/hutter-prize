# Slot 07 — test-time training (dynamic evaluation) of the transformer during coding
Claimed: 2026-11-19. Branch `exp/07-dyneval` (from `main`, for `harness/gpu`), worktree `$HP_WORK/wt/07-dyneval`,
code in `harness/gpu/dyneval/`. Notes: `docs/notes/07-dyneval.md`.
Goal: bits/token saved by online (causal, score-then-update) adaptation of float side parameters of the deployed
int4/int8 transformer (row gains/biases of the quantised sites, KDA float parameters, AttnRes queries, the
prior-mixing head, logit bias / unembedding delta, small LoRA adapters), as a function of update frequency and
the fraction of positions that get a gradient; converted to KB of S per CPU-hour. GPU simulation on slices of the
full package in stream order (L0-style), shipped strict weights as the base. Budget ≤ 15 GPU-h, 1-GPU jobs.
Not covered: weights themselves (slots 03/04), width (slot 05), CPU components (slot 06).
