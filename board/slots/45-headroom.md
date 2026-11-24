# Slot 45 — headroom ledger: which component of p2l2x20 still has slack?

Claimed 2026-11-24 UTC. Branch `exp/45-headroom` (worktree `$HP_WORK/wt/45`, from `exp/24-build` + `exp/17-bitdump`),
runs `$HP_RUNS/45-headroom/`. Budget ≤ 200 CPU core-h and ≤ 5 GPU-h on 2026-259. Bounds only: no attempt rows.

## Question
The leader's recipe is at the published frontier on every axis (slot 41). For each component of the current best
system (cmix-neif 2.0 programs + our QAT container p2l2x20, S = 93,251,989 B, payload 85,803,957 B): an upper bound on
what improving that component alone could gain (MB of S), the measured gap to it, and how tractable it is.

## Measurements (methods pre-registered in board/log.md, 2026-11-24T13:35Z)
1. Loss map by content class and by predictor (per-byte L1 dumps; lexical classifier on the coder stream).
2. Hindsight mixing bound (new wide per-bit dump of the final mixer's inputs, p2l2x20, 50–75 MB of stream).
3. Transformer: (a) per-group split of the quantisation gap (GPU ≤ 5 h), (b) free-weights scaling bound (paper,
   slots 28/33), (c) bf16 vs int4 per content class.
4. Cache: slot 43's result (cited, not duplicated).
5. Preprocessing: oracle on near-deterministic markup from the loss map.
6. Run time: spare hours and KB/h.

## Output
`docs/notes/45-headroom.md` (ledger table + evidence), log entries, scoreboard rows (bounds), compute rows.

## Status
* 2026-11-24T13:35Z claimed; full coder stream rebuilt from the package (sha256 c35d3073…, = upstream's).
* 13:50Z M1 loss map (p2l2x20 to 49.6 MB, shipped to 149.8 MB), M5 oracle ≈ 4 KB; interim message to the lead.
* 15:00Z M3a/M3c on GPU (1.44 GPU-h): QAT gap 0.070 bits/token; per-group PTQ split 30× uneven per weight; per-class
  gap +4 % (prose) … +12 % (Unicode).
* 18:40Z M2 early slice: mixer at its bound (≤ 0.011 % in hindsight). Ledger in docs/notes/45-headroom.md.
  Still running: 50–75 MB wide dump (18454882) → M2 primary (18460057) and lossmap2 (18455445), each appends its
  result to board/log.md automatically (18460935, 18460960). Slot 43's cache result to be cited when it lands.
