# Slot 67 (fresh explorer): the priced objective — does the trainer pay for bytes and loss at the rates S pays?

## Approach
The transformer is trained offline with a task loss (cross-entropy per token) plus a size term on the int4 weight codes.
Its optimum is only S-optimal if the ratio between the two terms equals the ratio S actually pays:
* a container byte costs **2 bytes of S** (it ships in both programs);
* a byte of transformer cross-entropy costs only **≈ 0.77 bytes of S** (coder pass-through; 0.51 on hard bytes, and
  capacity bought by more weight bits tends to land on hard/rare bytes).
So the correct price is ≈ 2.6–3.9 bytes of stream cross-entropy per container byte. If the trainer's λ was set
in other units (bits vs nats, per-token mean vs total, weights ×1, no pass-through), the model holds the wrong number of
bits per weight. With an exponential rate–distortion model around the optimum, a λ off by a factor k costs
(a / 2 ln 2)·(ln k − 1 + 1/k) with a = 2·9.45 M/8 B ≈ 2.36 MB per bit/weight: k = 1.5 → 0.12 MB, k = 2 → 0.33 MB,
k = 2.6 → 0.58 MB. The family is worth ≥ 0.3 MB only if λ is off by ≈ 2× or more.

This questions one of the main line's numbers directly: the size penalty's trade between bytes and loss.

## What I deliberately do not assume
* That the λ inherited from upstream (or tuned on L0 bits/token) was chosen at S's exchange rate.
* That the size proxy in the trainer equals the container bytes per unit of λ (units and normalisation are checked).
* That slot 28's width optimum (taken at one λ) implies the bits-per-weight optimum at that width.
* That uniform 0.77 is the right pass-through for gains bought by weight bits.

## Falsifying experiment (zero GPU, first)
1. Read the trainer's loss: units of the CE term and of the size term, normalisation, the λ used by the shipped QAT
   arm; compute the implied price (stream bytes of CE per container byte) and compare with 2/0.77 = 2.6 (and 2/0.51).
2. Re-score every existing QAT arm that differs in λ / size-term strength with exact container bytes and C40 (or coder)
   bits, at S's exchange rate, and fit the local bytes-vs-loss slope.
* **Kill line**: the implied λ is within 1.9× of the correct price **and** no existing arm re-scored at the correct
  price beats the shipped λ by > 50 KB of S.
If it passes: one QAT fork at the corrected λ from the current parent (≤ 5 GPU-h, ladder-sized first).

## Untried families (my list, ceilings in bytes of S)
* Capacity reallocation in training: down-weight tokens the CPU side codes almost free (long repeats beyond the
  2,048-row window, PPMd-confident), which the network memorises in-sample with weight bytes paid twice
  (questions "the share of the 487 M tokens the network needs to learn"); 0.3–0.7 MB if ≥ 10 % of in-sample loss sits
  there. May overlap slot 09's "complement the CPU models".
* Is the ~700-epoch regime converged? Loss slope per doubling of epochs at the end of the fp parent and QAT;
  ≥ 0.005 bits/token per doubling ⇒ 0.2–0.5 MB for offline compute only.
* Price of a CPU hour: int8 (VNNI) activation kernels to free 9–13 h of transformer time; buyers ≤ 40 KB/h ⇒ ≤ 0.4 MB.
* Weights paid twice: an analysis network shipped only in comp9 computing non-causal per-document latents (text-VAE
  literature and slot 17 say ≈ 0).
* Re-Pair/grammar compression of dictionary codes to cut rows (slot 34/22 say < 0.2 MB).
* Seed-dithered second weight copy as a 0-byte ensemble (≈ 0, slots 25/53).
* Jointly trained per-document cluster code (< 0.1 MB after side info).
* Judge-machine time conversion (GB5 vs SIMD-bound inference): headroom, not a gain.

## Status 2026-11-25T18:10Z — closed
* Claimed family (λ priced at S's rate): **dead by reading** — slot 04 swept λ ×1–×3 at full scale and slot 24 measured
  the coder slope on those arms (0.755–0.786); optimum 5.75e-9 vs p2l2x20's 5.4e-9 (k ≈ 1.06, ≤ 10 KB left).
* F3 (700-epoch convergence): dead by reading (QAT converged; bf16 parent gains keep ≈ 20–25 % through QAT).
* F2 (share of tokens the network must learn): **killed at its first measurement** (GPU 18481798, 0.3 GPU-h): only
  0.6–0.8 % of the in-sample advantage sits on rows whose PPMd prior gives p ≥ 0.9; bound 10–14 KB vs 0.3 MB.
* Write-up: docs/notes/67-priced-objective.md.
