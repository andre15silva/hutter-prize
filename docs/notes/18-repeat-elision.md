# Slot 18 (fresh explorer): long-repeat elision / whole-row skip — negative

Branch `exp/18-repeat-elision` (worktree `$HP_WORK/wt/18`), code in `harness/explore18/`. Evidence in
`$HP_WORK/runs/18/`. No engine changes: the driver simply does not call `step()` for an elided row.

## Families considered before reading the main line (ceilings were guesses at that point)
1. **Long-repeat elision** (this slot): rows inside long verbatim repeats are coded without the transformer and
   removed from its context; freed time 85-150 KB/h. Guess 0.25-0.8 MB. **Measured: dead.**
2. Two-pass per-article latent side information (taken by slot 17 at the same time).
3. Rate-aware (MDL) weight training (already in the leader: C1 size term; slot 04).
4. Rule reading: weights counted once if compressor = decompressor (3.7 MB if true; not pursued, rules text says the
   archive is self-extracting and the leader's S counts both).
5. Token-level instead of bit-level mixing of CM predictions with the transformer (< 0.3 MB guess).
6. Within-document long-range memory for the 2,048-row window (12 of 16 layers are already whole-document KDA).
7. Encoder-side per-article choice among shipped model variants (comp9 has no spare time; small).

## Value of a skipped row
26.5 h / 544 M fed rows = 175 us per row = 0.033-0.058 bits per skipped row at 85-150 KB/h (slot 10's figure).
A *whole* skip (no K/V, no KDA update, no head) is the only kind that saves the full 175 us (slot 13 showed partial
exits save nothing measurable).

## 1. Zero-shot replay on the shipped engine (job 18377675)
`row_skip.cpp`: the slot-03/13 fixture (300 C40 documents, 1,423,022 scored rows, seed 1), deployed numerics; a flagged
row is simply not stepped. Marked-row cost uses a static mix {transformer, PPMd prior, match one-hot} fitted per match
class (`skip_mix.py`, `thr_sweep.py`); "without" drops the transformer from the mix.

| rule | share | with tf | without | loss per marked row |
|---|---:|---:|---:|---:|
| match class >= 15 (>= 120 B match) | 5.7 % | 0.310 | 0.586 | **0.276** |
| match class >= 12 | 7.6 % | 0.339 | 0.644 | 0.306 |
| prior max >= 0.98 (pq >= 250) | 17.4 % | 0.036 | 0.079 | 0.043 |
| prior max >= 0.996 (pq >= 254) | 8.9 % | 0.019 | 0.040 | 0.021 |

**Long repeats are not cheap rows.** Inside matches of >= 120 B the match byte is wrong 8 % of the time and the
transformer carries those events; dropping it costs 5-9x the time value. The repeat framing of this slot is dead on
its first measurement. Prior-confident rows pass the marked-row floor, but whole-row skip damages the rows that follow,
zero-shot: +0.31 bits per unmarked row at prior >= 0.99, +0.05 at match class 15.

## 2. Does retraining remove the context damage? CPU proxy (jobs 18377702, 18377715)
`gap_proxy.py`: 4-layer d=192 causal transformer, input token + previous token, PPMd prior logits added at the output,
3,000 steps of 16 x 512 rows on 22 M C40 tokens; arm B trains on the gapped sequence. Eval on the last 2.5 M tokens.

| thr | seed | base | retrained gapped | zero-shot gapped |
|---|---|---:|---:|---:|
| 0.99 | 1 | 2.4516 | -0.0032 | +0.0209 |
| 0.996 | 1 | 2.3663 | -0.0063 | +0.0135 |
| 0.996 | 2 | 2.3659 | -0.0033 | +0.0139 |

At proxy scale the retrained gapped model is slightly *better* (more text per window, no capacity on trivial targets).
WEAK: the proxy's zero-shot damage is 18x smaller than the shipped model's (section 3), and slot 20 measured that a
retrained 2.0 model keeps 44 % of the zero-shot damage of a shorter window.

## 3. Real coder, L1 10 % prefix (jobs 18377891, 18379498)
Branch `exp/18-skip-l1` (on slot 10's L1 branch): `-DL1_SKIP_MODE=1|2 -DL1_SKIP_THR_E4=<thr x 1e4>`. A plain stream
row (no pre/post/prefix block, not gated, not text start, no title mask) whose PPMd prior row has max >= thr is marked:
the mixers see the title-mask zone and a neutral transformer slot (as slot 10's template abstain). Mode 1 still feeds
the row; mode 2 skips `step()`. Bytes are exact against `compressor/doc/stream_rate.tsv` (all arms equal the reference
to 12.5 MB, where the first marks fall).

| arm | marked (of 34.27 M plain rows) | delta B at 49,605,930 | bits / marked row | extrapolated S |
|---|---:|---:|---:|---:|
| mask, 0.9961 | 139,438 | +789 | 0.045 | -6 KB |
| skip, 0.9961 | 139,438 | +5,550 | 0.32 | -58 KB |
| mask, 0.98 | 6,474,481 | +46,718 | 0.058 | -683 KB |
| skip, 0.98 | 6,474,474 | +905,416 | 1.12 | -14.4 MB |

(Extrapolation: the 24.6-49.6 MB interval delta scaled to the 476 MB of articles, plus the delta before it.) In the
coder, PPMd's max rarely reaches 0.996 (0.4 % of rows, most in the text-start pseudo-articles), unlike in the training
package fixture (8.9 %); 0.98 marks 18.9 %.

**Time.** Mode 2 at 0.98 runs 1.276e13 fewer user instructions (-10.6 %): 1.97 M per skipped row, about 260 us at
reference speed. A skipped read row is worth 0.049-0.087 bits at 85-150 KB/h, more than the 175 us average row.

## 4. Verdict
* Masking alone (context intact, the best case of perfect retraining) costs 0.045-0.058 bits per marked row in the real
  mix, about twice the static-mix proxy: the mixers lean on the transformer even where PPMd is confident.
* At 0.98: -0.68 MB of bits vs ~6.2 h freed (0.53-0.93 MB), net -0.15..+0.25 MB **before** any context damage.
* Zero-shot context damage is 0.25 bits per unmarked row (-14 MB). At slot 20's 44 % retention it is about -6 MB; even
  5 % retention eats the whole margin. A gap-trained model would also need new training packages, a coder change and a
  full retrain. **No GPU request; family closed.**

## What would have to be true to reopen it
A retrained model whose damage retention is below ~2 % (the CPU proxy says < 0, the only real retrained number in the
project says 44 %), and a mix that handles transformer-less rows at the static-mix cost (0.02-0.03 bits/row).

## Families not pursued (from my list, for the next explorer)
* Token-level (rather than bit-level) mixing of CM distributions with the transformer: unmeasured.
* Within-document memory beyond the 2,048-row window: largely covered by KDA layers, unmeasured.
* Encoder-side choice among shipped model variants per article: comp9 has no spare time; small.
