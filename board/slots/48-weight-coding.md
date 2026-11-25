# Slot 48 — cheaper coding of the int4 weights at equal function

Claimed 2026-11-25 UTC. Branch `exp/48-weight-coding` (worktree `$HP_WORK/wt/48`, from `exp/45-headroom` for slot 45's
many-variant evaluator), code `harness/slot48/`, runs `$HP_RUNS/48-wcode/`. Budget ≤ 10 GPU-h, ≤ 40 CPU core-h,
account 2026-259 (2026-167 if 259's queue estimate is > 3 h).

## Claim
Ideas 1, 2 and 4 of `docs/notes/41-litreview/weightcoding.md` §(b), cheapest first, on the plain ±7 p2l2x20 / parent2:
1. Transform-coding audit: coding gain G per tensor (plain and K-FAC-weighted), net = 0.5·log2 G − 0.10 − basis cost.
   Kill: net < 0.05 b/w.
2. Dependent (8-state trellis) quantisation vs scalar ECSQ at matched coded bytes, PTQ on bf16 parent2, strict CE
   on a slice. Kill: DQ < 0.003 bits/token better at equal bytes, or odd levels refill without a rate gain.
3. Bits-back coding of near-tie codes on p2l2x20: sample codes from r ∝ 2^(−c), measured ΔCE vs predicted.
   Kill: measured flip cost > 2× predicted, or net saving < 60 KB of S.

Not touched: precision map (slot 46), int4 kernels, full compress runs.

## Status
* 2026-11-25 00:50Z claimed.
* 01:35Z step 1 killed: transform coding net −1.6…−1.7 b/w (cv gain ≤ 0.026 b/w); K-FAC-weighted gain 1.46 b/w is not
  reachable with int4 kernels (run-time transform).
* 02:00Z step 2 PTQ screen passed: dq8 beats ECSQ by 0.04–0.41 bits/token at equal bytes (3.0–3.33 MB), but DQ's
  range halves within ±7 and its advantage ends at ≈ 3.35 MB (p2l2x20: 3.41 MB). relu² gauge side test killed.
  QAT ladder proposed, not run. Step 3 (bits-back): full-package gradient running (18466661).
