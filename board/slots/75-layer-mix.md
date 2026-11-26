# Slot 75 (fresh explorer): the KDA : window-attention layer mix, bought with the unspent hours

Claimed 2026-11-26 (after the collision withdrawal in `75-backlink-rows.md`). Direction 1 of the round (use the run time
differently).

## Approach
The leader's 16 layers follow a fixed pattern of three KDA (linear-attention) layers and one window-attention layer
(2,048 rows), inherited from `cmix-neif-1.0` and chosen when run time was binding. The 3:1 mix was never varied in this
project (slot 71's note; slot 69 ranked a swap below the bar by reading, unmeasured). Today 5.3 h of the limit are
unspent and slots 08/22 can free ~7 h more, but no buyer pays >= 40 KB/h. Window attention is the one place where
trained evidence prices time high: slot 20's retrained 2048 -> 1024 arm cost +0.0080 bits/token for 2.56 h
(~140-180 KB/h). This slot measures whether *more window-attention layers* (a KDA mixer replaced by, or joined with, a
window-attention mixer) buy the spare hours.

## Ceiling arithmetic
* Time: a window-attention mixer costs ~1.475 h (slot 69's kernel accounting); a KDA mixer's state work ~0.23 h (slot
  56: +2.7 h for a second state block in 12 layers). A swap costs ~+1.25 h; 5.3 h spare -> 3-4 swaps (pattern towards
  1:1), up to ~9 with slots 08/22's hours.
* Bytes: a KDA mixer (q, k, v, o 192x192 plus gates and convs, ~0.16 M params) is larger than a shared-KV window mixer
  (q, o 192x192, k, v 192x64 plus value embedding, ~0.11 M): a swap saves ~40-50 KB of S.
* Bits: 0.3 MB from 4 swaps needs ~0.0016 bits/token per swap at full size after QAT (0.047 MB per 0.001). Plausible
  range 0-0.003 per swap (window halving in 4 layers is worth 0.008; Kimi Linear puts 3:1 near its optimum at 48 B).
  Ceiling 0.3-0.5 MB at the optimistic end, central estimate well below.

## What I will deliberately not assume
* That the 3:1 pattern is S-optimal now that time is not binding (it was set under a binding time limit).
* That slot 69's null on extra query heads (same shared KV head, same depth) transfers to attention at new depths with
  its own KV head.
* That a damaged-start swap measures the swap's value: I bound it with a function-preserving arm (window mixer added in
  parallel to a KDA mixer, zero-init output) and measure the swap itself next to it.
* That a ladder gain survives QAT (r reported as 1, flagged).

## Falsifying experiment (first, <= 5 GPU-h)
Slot 33's calibrated ladder in slot 44/69's fine-tune mode (rungs k40/k20/k10, 16 epochs at lr 5e-4, reference = the
finished matched control `ftlr0.0005/ctl`, ln-N fit to N_full = 9,285,596). Arms: `add2` = a window-attention mixer
added in parallel to the KDA mixer of two KDA layers (zero-init output projection: function-preserving); `swap2` = those
two KDA mixers replaced by window-attention mixers. Kill line in `board/log.md` before submission.

## Untried-families list (mine, written before reading the main line; ceilings in S)
1. Integer int8 x int4 inference kernel, hours to a buyer (0.15-0.6 MB) - slot 08's; leader already int8.
2. Non-weight program bytes (~0.1-0.2 MB) - slot 11 measured <= 16 KB.
3. Comp9-derived parameters shipped once (<= 0.15 MB) - slot 12's.
4. Backlink / rare-word retrieved context rows (0.1-0.5 MB) - slot 54's (killed).
5. Training-loss reallocation away from CM-easy tokens (<= 0.2 MB) - priced by 09/67.
6. Document-level experts at fixed bytes (~0: dense > MoE per parameter).
7. Architecture family swap at equal bytes (0.2-0.5 MB; needs a from-scratch ladder, ~40 GPU-h).
8. Prefix/state caching for templated article openings (time freer, < 1 h).
9. Encoder-side choice between equivalent tokenisations with bits-back (~3 KB, slot 11).
10. Hadamard/incoherence rotation before int4 (dead by reasoning: entropy-coded heavy tails are cheaper).
Considered after reading, before this claim (killed without a job or by a quick exact count, see board/log.md):
11. Joint density model of the census record block (1.45 MB): bits saved are logarithmic in residual variance; a 21 %
    cut needs ~8x lower variance per value; ceiling ~0.04-0.12 MB.
12. Copy codes for repeated spelled words: on the dump (slot 09, 3.07 MB of articles) a spelled word repeated within
    4 KB costs 1.18 bits per occurrence in total; nothing to take.

## Status 2026-11-26T09:35Z — closed (KILLED)
Ladder s4w2048 / s4w512 (4 KDA mixers → shared-KV window mixers, zero-init output): e16 gaps +0.029/+0.031/+0.025 and
+0.029/+0.030/+0.024 (k40/k20/k10); ln-N prediction +0.0202 / +0.0176, corrected +0.0255 / +0.0222 > kill line +0.0047.
ΔS +0.87 / +0.71 MB worse despite −0.32 MB of bytes. GPU 2.07 GPU-h (jobs 18484302, 18484320). docs/notes/75-layer-mix.md.
No family left above the bar on my list.
