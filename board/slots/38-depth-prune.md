# Slot 38 — depth and head pruning: can removing whole layers or attention/KDA heads pay in S?

Claimed 2026-11-24 UTC. Branch `exp/38-depth-prune` (worktree `$HP_WORK/wt/38`, branched from `exp/33-scaling-ladder`
for the ladder code), code `harness/slot38/`, runs `$HP_WORK/runs/38-prune/`. GPU cap 15 GPU-h (account 2026-259,
late-binding slots), CPU cheap.

## Claim
Slot 28 closed uniform MLP-width cuts (×0.75 +0.64 MB, ×0.5 +1.0 MB). Depth (whole layers / AttnRes block pairs)
and head pruning were never tested. They could differ if single layers or heads are near-redundant.

## Method
1. Exact break-even ΔCE per unit from the real parameter counts and p2l2x20's per-weight code costs (slot 31's
   `cost.npz`), S = 2 × container bytes, K = 46.6 MB of S per bit/token.
2. Eval0 ablation map (no training) on parent2 (bf16) and p2l2x20 (strict, from the container), on the k40 rung
   package: each layer, each mixer, each MLP, each AttnRes pair, each KDA head and each attention query head.
   "Removing" under AttnRes replace mode = the sub-layer neither runs nor emits (no zero source is added: a zero
   source would take softmax weight, logit 0). Heads: their slice of the output-projection input is zeroed.
3. Pre-registered gate (in board/log.md before measuring) → slot 33's ladder in prune mode (k10/k20/k40, lr 5e-4,
   16-epoch recovery plan against the existing matched controls, ln-N fit, ±2 SE band), `own_gates` on every arm.
4. Kill when the predicted ΔS ≥ 0 or the band does not reach −0.2 MB.

## Outcome (2026-11-24): NEGATIVE, closed
No layer, AttnRes pair, sub-layer or head is near-redundant. Eval0 damage is ≥ 16.6× break-even for every unit (gate:
10×). The diagnostic ladder killed L15 (+0.32 MB) and left P3 undecided (−0.08 ± 1 MB). Full scale killed P3: e4
+0.0359 bits/token against a kill line of +0.0245, ⇒ ≈ +0.37 MB at e16. 8.5 GPU-h. Details: `docs/notes/38-depth-prune.md`.
