# Slot 46 — mixed-precision QAT (±15 where rounding loss per weight is highest)

Claimed 2026-11-24 UTC. Branch `exp/46-mixed-precision` (worktree `$HP_WORK/wt/46`; = exp/04-qgap + exp/04-loader),
code `harness/gpu/qgap/` (mixed map, envs) and `compressor/src/tf1/` (engine path for ±15 rows), runs
`$HP_WORK/runs/04-qgap/full/arms/m46-*`. GPU cap 25 GPU-h (account 2026-259; 2026-167 if 259's queue estimate > 3 h).

## Claim
Slot 45's "Next experiments 1": QAT with a per-tensor precision map. ±15 for the head, the embeddings and (arm B) the
plain attention layers 3/7/11; ±7 elsewhere; optionally ±3 on the lowest-loss MLP-down groups (arm C). 5-epoch screen
from parent2 with the p2l2x20 recipe; ΔS = 0.765·ΔCE·N/8 + 2·Δcontainer with real NP2 bytes against a matched
5-epoch control. Kill line ΔS ≥ −30 KB at 5 epochs.

## Status
* 2026-11-24 claimed; implementation (mixed map, NP2 ±15 encoding, engine loader/kernels) in progress.
* 2026-11-24 ~19:00Z: tooling done (mixed-map, MIXED_SPEC, np2w.py ENC_INT5W; ctl byte-identity and synthetic ±15
  round trip passed); pre-registered in board/log.md; arms m46ctl/a/b/c submitted (18461198–201). Engine loader +
  wide kernels in progress on the branch (helper).
* 2026-11-25T01:40Z: all five arms scored (strict CE + real NP2 bytes). ±15 A/B killed at s = 0.5 (−7.6 / −1.1 KB);
  C (+ ±3 MLP-down) −116 KB, its ±3 part −115 KB vs B; wd0 −26 KB (killed, marginal). Retention ≈ 10–13 %.
  GPU 29.3 of 33 GPU-h. Engine verified on a synthetic ±15 container; trained-container engine runs pending.
  Note: docs/notes/46-mixed-precision.md. 20-epoch / combined arms: the lead's call.
* 2026-11-25T17:15Z: 20-epoch m46d3x20 (p2l2x20 + ±3 MLP-down) killed: ΔS +0.6 KB at s = 0.765. Measured L1 slope is 0.746,
  giving −2.3 KB. **Slot closed.** GPU 49.6 GPU-h.
