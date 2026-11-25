# Slot 52 — dictionary code assignment co-designed with the transformer (fresh explorer)

Status: claimed 2026-11-25; closed at proxy level the same day (≈ 0.10–0.30 MB projected, below the bar; see docs/notes/52-dict-codes.md).

## Approach
The word transform maps dictionary words to short byte codes, and the transformer predicts those code bytes one row at
a time. Which word gets which code decides how P(word) factorises over the rows: if the first code byte names a
coherent class (as in a class-based language model), the small network predicts the class and then the member; if the
classes are arbitrary (frequency bands, alphabetical runs), the network has to compute a word distribution internally
and marginalise it onto unrelated groups. This slot asks whether re-assigning codes (same words, same code lengths,
lossless bijection, zero extra bytes) so that code prefixes follow the classes the network itself finds natural lowers
the transformer's bits per original byte by enough to matter (bar: ≥ 0.45 % relative, ≈ 0.0064 bits/token ≈ 0.3 MB).

## What I deliberately do not assume
* That the existing dictionary order, tuned in the CM lineage (phda9 / starlit / fx-cmix) for context models, is also
  good for the transformer.
* That a byte-level transformer is insensitive to the code assignment because "it learns embeddings anyway".
* That a gain seen on a small proxy model survives at full scale (it must be checked on a scaling rung).
* That the CPU context models are indifferent to the change (they see the same stream; checked at L1 if L0 passes).

## Falsifying experiment (first, cheap)
Small byte-level transformers trained from scratch on the same slice of the transformed stream, three arms with equal
budget: (a) current code assignment, (b) a random re-assignment within each code-length class, (c) a clustered
re-assignment. Kill line (written in board/log.md before running): if |bits(b) − bits(a)| < 0.3 % of bits per
original byte, the axis is flat and the family is dead; if (c) does not beat (a) by ≥ 0.45 % at the proxy, dead.

## Untried families (my list, ceilings in bytes of S)
1. (claimed) dictionary code assignment for the transformer: 0.2–0.7 MB.
2. Within-article reorder (categories / interwiki / infobox type moved to the article start): 0.1–0.4 MB.
3. Exact CPU-model outputs (match model prediction and length, PPM top symbol) as zero-byte transformer inputs:
   0.2–0.5 MB (close to slot 14).
4. Count-once: data derivable from enwik9 rebuilt by comp9 and shipped only in archive9: ≈ 50–120 KB.
5. Shrink the transformer and reinvest the freed hours and bytes in zero-byte online models: ≈ 0 (needs ≥ 100 KB/h).
6. Selective self-ensemble (second view with the same weights on the hardest rows): ≤ 0.26 MB.
7. Ternary / 2-bit wider transformer with LUT CPU kernels: 0.5–2 MB (main-line territory, slot 51).
8. Exact wikitext parser-state features as zero-byte transformer inputs: 0.1–0.5 MB.
