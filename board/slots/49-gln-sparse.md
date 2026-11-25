# Slot 49 — GLN halfspace gating of a mixer by the transformer state; timing of sparse-wide int4 MLPs

_Claimed 2026-11-25. Branch `exp/49-gln-sparse` (worktree `$HP_WORK/wt/49`, from `exp/24-build`), runs
`$HP_RUNS/49-gln-sparse/`. Budget ≤ 120 CPU core-h on `berzelius-2026-259` (berzelius-cpu). **No GPU.**
Note: docs/notes/49-gln-sparse.md. Sources: docs/notes/41-litreview/nncompress.md idea 3 (review #11),
weightcoding.md idea 3 and arch.md idea 1 (review #4)._

## Claim
1. **GLN-style gating (CPU, coder).** The weight row of one mixer is selected, in addition to its own context, by
   m = 4 or 6 sign bits of fixed ±1 random projections (seeded, nothing shipped) of the transformer's last-layer state
   (`Tf1Engine::LastHidden()`, 192 floats, standardised by a running mean/std frozen after 2^20 live bytes). Rows are
   learned online by the mixer's usual update. Hosts: the final mixer's add row (24-way path × confidence selector) and
   the layer-0 mixer keyed by the fxcm confidence (`auxiliary_context_`, 16 values, a column the frozen BITLSTM does
   not read). Measured with L1 partial runs to 10 % against a control in the same job and slot 24's p2l2x20 dump.
   Kill: < −8 KB at 10 %, or > +0.2 h at full length.
2. **Sparse-wide MLP kernel timing (CPU).** int4 sparse (CSR / 4:8 / 2:4) matvec in the engine's layout against
   `qmat_dense`, d_mlp 2048 at 50 % vs dense 1024, one pinned EPYC 9534 core, one token at a time. Mask cost in bits.
   Kill: > 1.5× dense per nonzero, or > 2 h extra over 487 M tokens. If it passes: a written (not run) GPU ladder
   proposal.

Not overlapping: slot 42 (EG2 port: BITLSTM reset, SEMCACHE search/second cache), 43 (cache replay), 47 (FW head, closed).
