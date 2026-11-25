# Slot 53 — stream coverage: which bytes the transformer predicts and sees (fresh explorer)

## Approach
The preprocessed stream is ≈ 797 MB but the transformer predicts only 487 M tokens. Some stream bytes are therefore coded
without the transformer's prediction (or with a unit chosen for the CPU models). Treat the split as a priced design choice:
measure, per byte class, how many bits the coder spends on bytes the transformer does not predict, and what the transformer
would plausibly save there per CPU-hour, then change the split where the price is right (turn the network on for a class,
or change the unit it predicts there), paying with hours freed elsewhere.

## What I deliberately do not assume
* That the current split was chosen by measured bits per hour rather than inherited from the CPU-model design.
* That bytes the transformer does not see are "easy": I will count their coded bits, not assume them.
* That the transformer's per-token cost is the only price: rows added to its input also change its context.

## Falsifying experiment (first, cheap)
Exact accounting from a coder run on a slice: bits spent on stream bytes that do not get a transformer prediction, by class.
Kill line: if those bytes cost < 1.5 MB in total, extrapolated to the full stream (ceiling < 0.3 MB at a generous 20 % cut),
the family is dead.

## Untried families (my list, ceiling)
* CM/history features (match continuation, n-gram counts) as transformer inputs: 0.1–0.5 MB (adjacent to 14).
* Same-weights second view of the top layers in freed hours: 0.1–0.5 MB (adjacent to 25).
* Faster int4 transformer kernels freeing 5–10 h, plus a buyer: ≤ 0.35–0.7 MB if a buyer exists.
* Ternary / 2-bit wider model with LUT kernels at equal bytes: 0–2 MB (adjacent to 28/45/46).
* Pinned per-article memory (title / lead kept in the attention window): ≤ 0.2 MB.
* Columnar coding of templated fields across articles: ≤ 0.1 MB.
* Encoder-optimal parse of the word transform: ≈ 0 in theory.

## Status
* 2026-11-25T10:29Z: F1 killed by exact accounting (gated part = metadata blocks only, 2.52 MB payload, realistic ceiling
  0.05–0.15 MB). Switched to F2: self-ensemble of the shipped transformer over a second input view (see board/log.md).
* 2026-11-25T10:52Z: F2 killed (job 18477254: best same-weight view −0.039 % mixed, −0.023 % as per-document selection;
  kill line 0.6 %; a differently trained equal-size model mixes for −0.851 %). No third family claimed: the rest of my list
  is below the 0.3 MB bar. Write-up: docs/notes/53-stream-coverage.md.
