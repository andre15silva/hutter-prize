# Slot 84 — repeat residual: bits the full system still pays inside long earlier repeats

**Family (claimed 2026-12-04).** Read the failure of the whole system from evidence: find bytes that lie inside long
exact repeats of earlier enwik9 text (≥ 32–64 B, anywhere earlier in the file, not only within the 2,048-row window)
and measure how many bits the coder still pays on them. If that residual is large, code long repeats as explicit
references (genome reference-compression / srep-style long-range dedup ahead of the models), which also removes
those rows from the transformer's run time (a buyer-free source of hours). Direction 2 (preprocessing split) and
direction 1 (hours) of the prompt.

**What I deliberately do not assume.**
* That the match model / SEMCACHE / PPMd already make repeats nearly free. Slot 18's "repeats lose 0.28 bits/row
  without the transformer" suggests repeat rows are not free; I measure the bits actually paid.
* That repeats must be fed to the transformer as context (slot 18 says removing them costs context); a reference can
  still be expanded into the context window at no coding cost — only the per-row prediction work is skipped.
* That the dictionary-coded stream is the right place to look; I count matches on raw enwik9 bytes and on the stream.

**Falsifying experiment (cheap, CPU).** Exact long-match census on the real data (suffix-array / hash) joined with
an existing per-byte or per-token cost log of the coder or transformer. Kill line: bits paid inside matches of length
≥ L (after the first ~16 bytes of each match, which any reference would still need), minus ≈ 40 bits per reference,
summed over enwik9, < 0.3 MB ⇒ dead.

**Untried families (private list, one line each).**
1. (this) long repeats coded as references — ceiling guess 0.2–1.5 MB.
2. Language-of-origin aware spelling of novel words/names — 0.2–0.4 MB; kill: share of bits on first-occurrence words.
3. Surprise-regime (burst) context for mixer/SSE — < 0.1 MB (mixer slack ≈ 0).
4. Hard-token expert bought with freed hours, gated on transformer entropy — 0.3–0.7 MB gross before its bytes.
5. Encoder-chosen parse / bits-back over alternative tokenisations — ≈ 0 (slot 11 masking 3 KB).
6. Template-field prediction across articles (infobox values keyed by template+field) — 0.1–0.3 MB.
7. Mixer-harm audit (rows where the transformer alone beats the final coder) — small (slot 45).

**Status 2026-12-04: retired (negative, three families).** (1) Repeat residual: the reference-coding fix collides with
slot 18 (and slot 14 §3); measured anyway on slot 24's ship L1 dump: inside long matches the coder pays less per byte than
the context-free entropy of where copies end, so references cannot win. (2) Recall of earlier spelled words: seen runs
cost the coder 5.2 bits each; best string-level mixture ≈ −70 KB over the article stream. (6) Template field values seen
before cost 1.55 bits each; mixture ≈ 0. Write-up: `docs/notes/84-repeat-residual.md`.
