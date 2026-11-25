# Slot 40 — upstream's final low-LR "fp32" stage on p2l2x20

Claimed 2026-11-24 UTC. Branch `exp/40-fp32-finish` (worktree `$HP_WORK/wt/40`, from `exp/04-qgap` for the qgap
tooling), code `harness/gpu/fp32fin/`, runs `$HP_WORK/runs/40-fp32/`. GPU cap 15 GPU-h (account 2026-259).

## Claim
Upstream's chain ends with `07_fp32.json` (rx3a.py, phase fp32, 16 epochs, lr 1e-7 cosine to ×1e-8). Its eval moved
1.40948 (QAT e96, QAT-phase numerics) → 1.40507 (strict). Our QAT arms replaced the stage with a strict eval;
p2l2x20 never had it. Does the stage improve p2l2x20, and by how much S?

## Method
1. CPU: read the stage's code path (what trains, optimizer, quantiser, size term); count int4 code flips between
   p2l2x20's milestones e0019 → e0020 (Nagel 2022 oscillation signature).
2. Pre-register arms, kill line and S conversion in board/log.md.
3. GPU: the stage from p2l2x20's final state via rx3a.py; strict eval; NP2 export; ΔS = 0.765·ΔCE·N/8 + 2·ΔC.

## Status 2026-11-24T21:10Z
* f16s2 (pre-registered, 07_fp32 2 epochs): −0.00170, −79 KB. Passes. One epoch is enough (−68 KB).
* Post hoc: freezing the 1.07 M oscillating codes + 1 epoch: −0.0018, replicated (other data order −0.0019); −80/−83 KB.
* stk1 (freeze + 1 fp32-stage epoch): −0.00252, −113 KB, S ≈ 93,139,200 (extrapolated). L1 check running.
* Averaging milestones: killed (+65…+124 KB). Running: iterative freezing (18462119), L1 (18462319).
* Note: docs/notes/40-fp32-finish.md.

## Status 2026-11-25T01:10Z (slot done unless the lead extends it)
* Iterative freezing killed (+0.00018 vs frz3). L1 of stk1: slope 0.512, −4,999 B on the 10 % prefix ⇒ stk1 ≈ −74 KB,
  S ≈ 93,178,000 (extrapolated). Recommended: L3 full compress of the stk1 container (lead's call). GPU total 28.3 h.
