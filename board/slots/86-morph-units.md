# Slot 86 (fresh explorer, Dec 4, CPU-only) — morphology-factored word units (lemma code + inflection code)

## Approach (claimed 2026-12-04)
Preprocessing split, direction 2. Today the word transform maps each dictionary word form to its own code; "govern",
"governs", "governed", "government", "governments" are unrelated units, so the transformer's weights (the binding
resource: weight bytes count twice, hours do not) must learn each form's distribution separately from that form's own
occurrences. A reversible morphological transform writes an inflected form as lemma code + inflection code (+ an
exception code when the surface spelling is irregular), so every occurrence of any form trains the lemma's unit and the
inflection becomes a small, highly regular decision. The extra rows are paid with free hours.

Ceiling arithmetic: if inflected/derived forms with an in-dictionary stem carry ~10–15 MB of coder bits and the
factorised units are 2–4 % more data-efficient for a capacity-limited int4 model, 0.2–0.6 MB of S (0.3 MB of S ≈
0.0064 bits/token ≈ 0.35 % of transformer bits at the 0.77 pass-through).

## What I deliberately do not assume
* That a byte-level transformer already shares statistics across forms because their codes are similar — I check the
  code assignment and measure.
* That "more rows per byte" is bad: slot 34 found finer rows better at equal params (coarser code rows +1.2 %); slot 58's
  uncoded pause rows are not the same thing (here every row carries information).
* That the dictionary's current form inventory (built for CM models in the phda9 lineage) is the right inventory for a
  neural model.
* That the gain must show in a CPU proxy at small scale to exist at full scale — but the converse is used: a small
  from-scratch proxy flatters data-efficient designs (slot 71), so a proxy that shows no gain kills the family.

## Falsifying experiment (≤ 10 % of budget)
(a) Reading: does the leader's dictionary/transform already factor suffixes or give a lemma family a shared code
prefix? (b) Exact count on the real stream: share of transformer/coder bits on word forms that factor as an
in-dictionary stem + a regular suffix. Kill if (a) already factors, or (b) < 5 MB of coder bits (needs > 6 % then).
(c) One-sided CPU proxy (slot 34/52's small-transformer gate): factored vs unfactored stream, same text, equal params,
bits per original byte. Kill if factored is not better by ≥ 0.45 % at the proxy (pre-registered in board/log.md).

## Untried families (my list, ceilings)
1. (this) morphology-factored units: 0.2–0.6 MB.
2. Non-ASCII / script-aware units and HTML entities: 4.38 MB of non-ASCII bytes in enwik9 ⇒ ≤ 0.1–0.2 MB.
3. Zero-byte online word-level neural model bought with freed hours: 0.1–0.3 MB, low prior (54/17: new CPU contexts ≈ 0).
4. Subword (unigram/BPE) pieces for the out-of-dictionary tail: ≤ 0.3 MB optimistic; near 70/55/85.
5. Skeleton-first / lookahead orders inside an article: ≈ 0 (59, 10).
6. Bits-back over equivalent tokenisations: ≤ 10 KB (11).
7. Prose transformer + tiny markup specialist at equal bytes: < 0 (10).
8. Definitional-article-first order for first mentions: inside 09/30's order family.
9. Data-driven dequantisation bought with decoder hours: dead by 12/07.

## 2026-12-04 — result: dead; slot retired
(b) passed: inflected forms carry 13.9 % of article bits. (c) killed. Stem + inflection is +0.26/+1.10 % at d128 L4 and
+0.79 % at d256 L6. Inflection-first is +0.18/+0.39 % at d128. The factored words cost 5–14 % more, and the loss grows
with size. The rest of my list is dead by count or reading. Write-up: `docs/notes/86-morph-units.md`.
