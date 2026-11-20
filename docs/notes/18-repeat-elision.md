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

