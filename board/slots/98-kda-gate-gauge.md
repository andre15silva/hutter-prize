# Slot 98 — KDA gate bottleneck: exact GL(64) gauge fix (rank cut as upside)

Idea I08 of the Dec 22 idea swarm (docs/notes/96-idea-swarm/README.md §2 item 2; triage.json id I08). Parent: the
slot 80 model `b80w_fin` (strict 1.4090081 bits/token, NP2 3,469,278 B, S = 92,961,110).

## Approach
The 24 KDA forget/output gates are `LowRankCastedLinear` 192→64→192 (`up` 64×192, `down` 192×64, both int4 with
per-row bf16 scales). In float, (U, D) → (A U, D A⁻¹) for any A ∈ GL(64) is the same function; slot 35's census
(V/O and the residual only) missed it. Fixing the gauge (e.g. a 64×64 identity block, known to the decoder) removes
4,096 of 24,576 coded weights per gate. Rank 32/16 truncation is a second, independent arm.

## What I check first (CPU)
1. The symmetry in code: trainer `pysrc/model.py`, quantiser `pysrc/quantization.py`, engine `src/tf1/opt`.
2. Input-whitened SVD energy of W = D·U per gate (inputs collected on held-out documents with the CPU evaluator).
3. Exact NP2 bytes (full container, `np2w.py` of the b80w_fin export) for gauge-fixed gates requantised on the same
   grid (int4, per-row bf16 scale, |q| ≤ 7): pivoted identity on the up side, pivoted identity on the down side, and an
   orthonormal (LQ) gauge with a triangular block, each against a control that re-rounds today's gates by the same
   rule. Comparison at matched gate-output distortion (measured with the input covariance), so the saving is the
   gauge's and not the rounding rule's.
4. Float damage of rank-32 and rank-16 truncation (whitened SVD, paired CPU eval vs an untruncated control).

## Kill lines (pre-registered 2026-12-22, before any job)
* **CPU, gauge arm:** best gauge's NP2 saving < 15 KB per copy (30 KB of S), measured against the re-rounded control
  at the distortion where that control costs today's bytes (i.e. before any re-rounding loss) ⇒ the gauge arm is closed.
* **CPU, rank arm:** rank 32 goes to GPU only if its float damage (paired held-out CPU eval) < 3 × break-even
  = 0.0138 bits/token (break-even 0.0046).
* **GPU (only if a CPU arm passes):** gate-only QAT finish from the slot-80 latent with the gauge fixed (and rank 32 if
  it qualified), scored by strict CE on the full package + real NP2 bytes; ΔS = 2·ΔC + 0.734·ΔCE·487,298,491/8 (also
  at 0.5). Net ΔS > −15 KB ⇒ closed. GPU cap 8 GPU-h, CPU cap 32 core-h, account berzelius-2026-371.

## Code and runs
Branch `exp/98-kda-gate-gauge` (worktree `$HP_WORK/wt/98`, from `exp/80-qat-bundle`), code `harness/slot98/`, runs
`$HP_WORK/runs/98-gate/`.

## Status
2026-12-22: claimed; kill lines registered.
