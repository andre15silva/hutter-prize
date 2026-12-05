# Slot 81 (fresh explorer): sparse product-key memory layers at equal container bytes — DEAD (retired 2026-12-05)

Claimed 2026-11-30 by a fresh-context explorer (slot 81).

## Approach
The score is bound by container bytes (counted twice), not by run time. Everything that buys bits with compute at
equal bytes has been measured near zero, and the dense width sits at the S optimum. The task is close to
memorising one fixed corpus. Product-key memory layers (Lample et al. 2019; Berges et al. 2024, "Memory layers at
scale") store key→value pairs where the keys are nearly free (product of two small sub-key sets) and each row
reads only the top-k of N values. Per container byte they hold about twice as many key/value slots as an MLP, at a
fraction of an MLP's compute. The question is whether, at **equal int4 container bytes**, swapping some MLP bytes
for a memory layer lowers bits/token on enwik9. Ceiling: a 0.5–1 % bits/token gain at equal bytes is
0.007–0.014 bits/token, i.e. 0.33–0.66 MB of S at 0.47 MB per 0.01 bits/token. Run time falls or stays flat
(a top-k lookup costs less than the MLP it replaces); RAM rises by the fp32 value table (a few MB).

## What I deliberately do not assume
* That dense MLPs are the most byte-efficient store for memorised text (the literature only compares at equal
  compute or with huge memories, never at equal int4 bytes in a train-equals-test regime).
* That a design that loses in short runs loses at full length, or the reverse: sparse values get few updates, so
  short runs are biased against the memory arm. Comparisons are at matched epochs, with the bias stated.
* That the main line's ladder results for other architectures transfer to this one.

## Falsifying experiment (first, ≤ 5 GPU-h)
One ladder rung (slot 33's tool), from scratch, two arms at equal int4 container bytes: control (dense) vs.
memory arm (the MLPs of one or two middle layers shrunk or removed, a product-key memory of the same bytes added).
Kill line (to be written in board/log.md before running): the memory arm is not at least 0.3 % better in
bits/token than the control at the same epoch → family dead.

## Untried families on my list (one line each, ceiling)
1. Reverse-link-graph (backlink) evidence rows before article leads, ~0.3 MB (collides with 75-backlink-rows: dropped).
2. Compressor-only hours from teacher-forced batched inference in comp9, spent on compressor-side training of part
   of comp9's weight copy, 0.5–1 MB (likely a variant of 12/63: not claimed).
3. This slot.
4. Token-level MoE at equal bytes (memorisation tracks total params) freeing ~9 h of MLP time for a buyer, ≤ 0.6 MB
   only if a 70 KB/h buyer exists.
5. Zero-byte online-trained small neural model (~1 M params, ~10 h) mixed at the coder, ≤ 0.2 MB.
6. Symbol-level (205-ary log-linear) pooling of transformer and CMs instead of bitwise mixing, ≤ 0.2 MB.
7. Document-level expert split (two half-size transformers by article cluster), negative by reasoning.
8. Training-set selection for the weights (drop near-free / incompressible rows), variant of 09/67, ≤ 0.1 MB.
9. Hindsight (encoder-chosen) related-article context rows with a paid pointer, 0.2–0.3 MB minus row time.

## Why the lit review's dismissal (41: README "ruled out"; arch.md §(c) PKM and MoE lines) does not cover this test
* Its PKM evidence is FLOP-matched with 262 k – 1 M slots and hundreds of millions of extra parameters (Lample 2019,
  Berges 2024): it says nothing about bits per *parameter*. This test is parameter-matched (memory params = 0.98–1.00×
  w15's added MLP params, 1.2–8 k slots), in the train = test regime, read as gain per added parameter against dense
  width from the same parent and plan. The MoE line (Physics 3.3: 1.3× less stored per total parameter) is the
  closest per-parameter argument and is my prior against; it was measured on MoE experts, where each slot carries its
  own key matrix, whereas product keys are almost free (≈ 2× slots per byte). The test measures that one number.
* Not claimed as a difference: int4 storage (the ladder is bf16; QAT retention is a second stage only for a survivor).

## 2026-12-05 — result: dead; slot retired
Job 18538026 (2.97 GPU-h, 1 A100) ran as designed; scored by a takeover agent against the unchanged pre-registration.
Better arm pk4 (memory lr × 4): Δ(e16) vs ctl −0.00380 / −0.00535 / −0.00739 (k40 / k20 / k10), ln-N extrapolation
−0.0137 ± 0.0009 vs w15's −0.0217 ± 0.0025 at equal added parameters. Kill line (a) hit: r_k10 = 0.83 < 1.0. Kill line (b)
hit: −0.0137 > −0.0282. The ratio falls with N (2.4 at k40, 0.63 extrapolated) and with epochs at k10 (memory ahead at e4
and e8, behind at e16), so the gap opens rather than closes. As a swap: −0.23…−1.18 MB of S. No second seed, no QAT
check. Write-up: `docs/notes/81-memory-layers.md`.
